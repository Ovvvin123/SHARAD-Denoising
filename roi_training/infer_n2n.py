"""Noisier2Noise inference: add noise, correct, average.

A network trained by roi_training.train_n2n maps a noisier image to the middle between
that image and the clean signal. Giving it the native image directly over-smooths, so
every pass

  1. adds measured speckle once more    Z = Y + alpha * M0,    Y = ln(P / 1e-4)
  2. corrects the output                X_k = ((1 + alpha^2) * f(Z) - Z) / alpha^2,   f(Z) = Z - model(Z)

and K passes with independent speckle are averaged, X = mean X_k. Back in power the
fixed log-mean offset c of speckle is undone:  x = 1e-4 * exp(X - c).

x estimates the power without speckle, on the assumption that the bottom-band speckle
represents the native noise; there is no clean ground truth to check it against.
raw / x is "what was removed" and should look like pure speckle: mean about 1,
log mean about c, log spread about 0.50.

  python -m roi_training.infer_n2n run --checkpoint runs/n2n_log_a1_pilot/checkpoints/best_n2n.pth \
      --tracks S_00523601 S_04424201 --out_dir outputs/<new directory> --device cuda

Only validation tracks are accepted: the test split is kept for the single final evaluation.
Figures show 10*log10(P) in dB at one image pixel per radar sample.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiment_utils import atomic_json, sha256_file
from roi_training import speckle
from roi_training.dataset import depth_bins
from roi_training.dataset_n2n import LOG_REFERENCE, SpeckleFields, log_power
from roi_training.infer import starts
from roi_training.train import ROOT, build_model

PIPELINE = 'roi_training_n2n_v1'
# files that define what the weights mean; the tiling and export code below is free to change
SEMANTIC_SOURCES = ('model_unet.py', 'roi_training/speckle.py', 'roi_training/dataset_n2n.py')
DEPTHS = ('shallow', 'middle', 'deep')
DECIBEL = 10 / np.log(10)                     # nepers of power to dB


# ---------------------------------------------------------------- model and correction

def load_model(checkpoint_path, device):
    """Model in eval mode plus its checkpoint; refuses changed semantics, data or speckle."""
    checkpoint_path = Path(checkpoint_path).resolve()
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('pipeline') != PIPELINE:
        raise ValueError('Expected a roi_training_n2n_v1 checkpoint')
    contract, args = checkpoint['contract'], checkpoint['args']
    for name in SEMANTIC_SOURCES:
        if not (ROOT / name).is_file() or sha256_file(ROOT / name) != contract['source_sha256'].get(name):
            raise ValueError(f'Model, speckle or transform source differs from training: {name}')
    for key, path in (('manifest_sha256', args['manifest']), ('speckle_table_sha256', args['speckle_table']),
                      ('speckle_fields_index_sha256', Path(args['speckle_fields']) / 'index.json')):
        if sha256_file(path) != contract[key]:
            raise ValueError(f'Frozen training input changed: {path}')
    model = build_model(argparse.Namespace(**args)).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def corrected_pass(model, noisier, alpha):
    """One estimate of the clean log signal from a noisier input, a float tensor B x 1 x H x W."""
    prediction = noisier - model(noisier)
    return ((1 + alpha ** 2) * prediction - noisier) / alpha ** 2


def validation_numbers(checkpoint_path, checkpoint):
    """The checkpoint's own validation MSE and its noise reference, read from the run directory.

    ``noise_bound`` exists for alpha = 1 only: the added and the native speckle are then
    exchangeable, so half the added power is a floor for any noise distribution. For another
    alpha, added / (1 + alpha^2) is that floor for Gaussian noise; measured log-speckle is
    skewed, so it is kept as ``gaussian_reference`` and never used as a pass or fail limit.
    """
    path = Path(checkpoint_path).resolve().parent.parent / f"validation_epoch_{int(checkpoint['epoch']):03d}.json"
    if not path.is_file():
        return None
    values = json.loads(path.read_text(encoding='utf-8'))
    alpha, added = float(checkpoint['contract']['settings']['alpha']), values['selection_identity_mse']
    return dict(epoch=int(checkpoint['epoch']), alpha=alpha, mse=values['selection_loss'], added_noise_mse=added,
                noise_bound=added / 2 if alpha == 1 else None, gaussian_reference=added / (1 + alpha ** 2),
                clean_mse=values['selection_clean_mse'])


def _checkpoint_info(checkpoint_path, checkpoint, passes):
    contract = checkpoint['contract']
    return dict(kind=PIPELINE, checkpoint=str(Path(checkpoint_path).resolve()),
                checkpoint_sha256=sha256_file(checkpoint_path), checkpoint_epoch=int(checkpoint['epoch']),
                inference='add measured speckle, correct, average K passes, undo the log-mean offset',
                passes=int(passes), alpha=contract['settings']['alpha'], log_mean_c=contract['log_mean_c'],
                log_reference=contract['log_reference'], mixed_precision=False,
                validation=validation_numbers(checkpoint_path, checkpoint))


def _fields_of(checkpoint):
    args = checkpoint['args']
    records = speckle.track_records(args['manifest'])
    return SpeckleFields(args['speckle_fields'], args['speckle_table'], args['manifest'], records), records


# ---------------------------------------------------------------- fixed blocks (roi_training.acceptance)

def speckle_pool(table, exclude_tracks=(), size=24, seed=20261116):
    """Validation tracks whose bottom bands supply the speckle for acceptance blocks.

    They use their own noise and none of them contributes an acceptance block, so the
    added speckle is independent of every measured block, pure-noise blocks included.
    """
    exclude = set(exclude_tracks)
    candidates = [track for track, entry in table['tracks'].items()
                  if entry['split'] == 'val' and entry['status'] == 'own' and track not in exclude]
    if len(candidates) < size:
        raise ValueError(f'Only {len(candidates)} validation tracks are free to supply speckle; {size} are needed')
    ranked = sorted(candidates, key=lambda track: hashlib.sha256(f'{seed}|{track}'.encode()).hexdigest())
    return sorted(ranked[:size])


def block_denoiser(checkpoint_path, exclude_tracks=(), passes=8, device='cuda', pool_size=24):
    """A ``fn(stack, seed) -> stack`` for roi_training.acceptance, power blocks in and out.

    All variants of one native block receive exactly the same K speckle blocks, which
    depend on ``seed`` alone.
    """
    if passes < 1:
        raise ValueError('passes must be at least 1')
    model, checkpoint = load_model(checkpoint_path, device)
    device = next(model.parameters()).device
    info = _checkpoint_info(checkpoint_path, checkpoint, passes)
    alpha, offset = float(info['alpha']), float(info['log_mean_c'])
    fields, _ = _fields_of(checkpoint)
    pool = speckle_pool(fields.table, exclude_tracks, pool_size)
    loaded = {}

    def field(track):
        if track not in loaded:
            loaded[track] = fields.field(track)
        return loaded[track]

    def denoise(stack, seed=0):
        stack = np.asarray(stack, dtype=np.float64)
        if stack.ndim != 3 or not np.isfinite(stack).all() or stack.min() <= speckle.EPS:
            raise ValueError('Blocks must be a finite, strictly positive stack N x H x W')
        log_stack = np.log(stack / LOG_REFERENCE)
        rng = np.random.default_rng([int(seed) % (1 << 63), passes])
        total, count = np.zeros_like(log_stack), np.zeros(stack.shape[1:])
        for _ in range(passes):
            track = pool[int(rng.integers(len(pool)))]
            noise, valid, _ = speckle.sample_block(field(track), stack.shape[1:], rng, tries=64)
            noisier = torch.from_numpy((log_stack + alpha * noise[None]).astype(np.float32)[:, None]).to(device)
            estimate = corrected_pass(model, noisier, alpha).cpu().numpy()[:, 0].astype(np.float64)
            total += estimate * valid[None]
            count += valid
        if not count.all():
            raise FloatingPointError('A block pixel received no measured speckle in any pass')
        return LOG_REFERENCE * np.exp(total / count[None] - offset)

    info.update(speckle_pool=pool, speckle_pool_rule='validation tracks with their own noise and no acceptance block')
    return denoise, info


# ---------------------------------------------------------------- can the network tell the two noises apart?

def _mean_and_error(values):
    values = np.asarray(values, dtype=np.float64)
    spread = float(values.std(ddof=1)) if len(values) > 1 else 0.
    return dict(mean=float(values.mean()), se=spread / float(np.sqrt(len(values))), n=int(len(values)))


def measure_noise_shares(remove, alpha, log_blocks, classes, draw, passes=16, margin=16, seed=20261117):
    """How much of the added and of the native noise is taken away from the noisier input.

    The correction X = ((1 + a) f(Z) - Z) / a, a = alpha^2, assumes that the network cannot tell the
    added speckle from the native noise: of any noise it may then remove at most the share a / (1 + a)
    (1/2 for alpha = 1). A larger share of the added speckle comes back inverted after the correction,
    a smaller share of the native noise stays in the image.

    ``remove(noisier)`` maps float32 N x H x W to what the network takes away, Z - f(Z).
    ``draw(rng, shape)`` returns one block of centred log-speckle and its validity mask.
    Per block, over all passes and without ``margin`` border pixels:
      added    <m, alpha M> / <alpha M, alpha M>
      on 'pure_noise' blocks, where the block itself is native noise, also the joint least-squares
      shares of the native noise (Y - block mean) and of the added speckle.
    Returns the block mean and its standard error per class. No clean ground truth is used.
    """
    log_blocks = np.asarray(log_blocks, dtype=np.float64)
    inner = (slice(None), slice(margin, -margin), slice(margin, -margin))
    native = (log_blocks - log_blocks[inner].mean(axis=(1, 2), keepdims=True))[inner]
    sums = {key: np.zeros(len(log_blocks)) for key in ('ma', 'aa', 'mn', 'nn', 'na')}
    for k in range(passes):
        rng = np.random.default_rng([seed, k])
        noise, valid = np.empty(log_blocks.shape), np.empty(log_blocks.shape, bool)
        for index in range(len(log_blocks)):
            noise[index], valid[index] = draw(rng, log_blocks.shape[1:])
        removed = np.asarray(remove((log_blocks + alpha * noise).astype(np.float32)), dtype=np.float64)[inner]
        weight, added = valid[inner], alpha * noise[inner]
        for key, product in (('ma', removed * added), ('aa', added * added), ('mn', removed * native),
                             ('nn', native * native), ('na', native * added)):
            sums[key] += (product * weight).sum(axis=(1, 2))
    a = alpha ** 2
    classes = np.asarray(classes)
    result = {}
    for cls in dict.fromkeys(classes.tolist()):
        pick = classes == cls
        entry = dict(blocks=int(pick.sum()), allowed=a / (1 + a), added=_mean_and_error(sums['ma'][pick] / sums['aa'][pick]))
        if cls == 'pure_noise':
            determinant = sums['nn'][pick] * sums['aa'][pick] - sums['na'][pick] ** 2
            native_share = (sums['mn'][pick] * sums['aa'][pick] - sums['ma'][pick] * sums['na'][pick]) / determinant
            added_share = (sums['ma'][pick] * sums['nn'][pick] - sums['mn'][pick] * sums['na'][pick]) / determinant
            entry.update(native=_mean_and_error(native_share), added_joint=_mean_and_error(added_share),
                         added_minus_native=_mean_and_error(added_share - native_share))
        result[cls] = entry
    return result


@torch.no_grad()
def noise_shares(checkpoint_path, blocks, classes, exclude_tracks=(), passes=16, device='cuda', pool_size=24,
                 batch_size=30):
    """``measure_noise_shares`` of a checkpoint on fixed power blocks, with speckle from the acceptance pool."""
    model, checkpoint = load_model(checkpoint_path, device)
    device = next(model.parameters()).device
    alpha = float(checkpoint['contract']['settings']['alpha'])
    fields, _ = _fields_of(checkpoint)
    pool = speckle_pool(fields.table, exclude_tracks, pool_size)
    loaded = {}

    def draw(rng, shape):
        track = pool[int(rng.integers(len(pool)))]
        if track not in loaded:
            loaded[track] = fields.field(track)
        noise, valid, _ = speckle.sample_block(loaded[track], shape, rng, tries=64)
        return noise, valid

    def remove(noisier):
        parts = [model(torch.from_numpy(noisier[start:start + batch_size][:, None]).to(device)).cpu().numpy()[:, 0]
                 for start in range(0, len(noisier), batch_size)]
        return np.concatenate(parts)

    blocks = np.asarray(blocks, dtype=np.float64)
    if not np.isfinite(blocks).all() or blocks.min() <= speckle.EPS:
        raise ValueError('Blocks must be finite and strictly positive')
    result = measure_noise_shares(remove, alpha, np.log(blocks / LOG_REFERENCE), classes, draw, passes)
    return dict(alpha=alpha, allowed=alpha ** 2 / (1 + alpha ** 2), passes=int(passes), classes=result)


# ---------------------------------------------------------------- whole ROI crops

@torch.no_grad()
def denoise_crop(raw, observed, field, model, device, alpha, log_mean_c, passes=8, seed=0,
                 patch=(176, 256), overlap=None, batch_size=16, tries=64):
    """Sliding-window noise-and-correct inference over one ROI crop.

    Every window of every pass draws its own contiguous speckle block, as in training.
    Corrected estimates are blended with the Hann weights of roi_training.infer. A pixel
    counts only in the windows and passes in which measured speckle was added to it.
    Returns the denoised power (NaN where there is no observation or no estimate).
    """
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape != np.shape(observed) or passes < 1 or batch_size < 1:
        raise ValueError('Invalid raw/mask shape, pass count or batch size')
    with np.errstate(invalid='ignore'):
        observed = np.asarray(observed, bool) & np.isfinite(raw) & (raw > speckle.EPS)
    log_image = log_power(raw, observed)
    patch_h, patch_w = patch
    overlap_h, overlap_w = overlap if overlap is not None else (patch_h // 2, patch_w // 2)
    coords = [(y, x) for y in starts(raw.shape[0], patch_h, overlap_h) for x in starts(raw.shape[1], patch_w, overlap_w)]
    # edge weights stay above zero so the outer border is covered
    window = (np.maximum(np.hanning(patch_h), .05)[:, None] * np.maximum(np.hanning(patch_w), .05)[None, :])
    total, weight = np.zeros(raw.shape, np.float64), np.zeros(raw.shape, np.float64)
    rng = np.random.default_rng([int(seed) % (1 << 63), passes])
    model.eval()
    for _ in range(passes):
        for first in range(0, len(coords), batch_size):
            selected = coords[first:first + batch_size]
            batch = np.zeros((len(selected), 1, patch_h, patch_w), np.float32)
            used = []
            for j, (y, x) in enumerate(selected):
                h, w = min(patch_h, raw.shape[0] - y), min(patch_w, raw.shape[1] - x)
                need = observed[y:y + h, x:x + w]
                noise, valid = np.zeros((h, w), np.float32), np.zeros((h, w), bool)
                if need.any():
                    try:
                        noise, valid, _ = speckle.sample_block(field, (h, w), rng, need=need, tries=tries)
                    except ValueError:              # no measured speckle reaches the observed cells of this window
                        pass
                batch[j, 0, :h, :w] = log_image[y:y + h, x:x + w] + alpha * noise
                used.append((y, x, h, w, valid & need))
            estimate = corrected_pass(model, torch.from_numpy(batch).to(device), alpha).cpu().numpy()[:, 0]
            if not np.isfinite(estimate).all():
                raise FloatingPointError('Nonfinite Noisier2Noise inference output')
            for j, (y, x, h, w, usable) in enumerate(used):
                share = window[:h, :w] * usable
                total[y:y + h, x:x + w] += estimate[j, :h, :w] * share
                weight[y:y + h, x:x + w] += share
    estimated = weight > 0
    log_estimate = np.where(estimated, total / np.where(estimated, weight, 1.), np.nan)
    denoised = (LOG_REFERENCE * np.exp(log_estimate - log_mean_c)).astype(np.float32)
    return dict(denoised=denoised, observed=observed, estimated=estimated, tile_count=len(coords),
                weight_sum=weight.astype(np.float32))


def removed_statistics(raw, denoised, mask, log_mean_c):
    """Brightness and the removed part raw / denoised over ``mask``. Not an accuracy: there is no clean image."""
    with np.errstate(invalid='ignore'):
        valid = mask & np.isfinite(denoised) & np.isfinite(raw) & (raw > speckle.EPS)
    count = int(valid.sum())
    if not count:
        return dict(pixels=0)
    before, after = raw[valid].astype(np.float64), denoised[valid].astype(np.float64)
    log_ratio = np.log(before / after)
    return dict(pixels=count, mean_ratio=float(after.mean() / before.mean()),
                removed_mean=float(np.mean(before / after)), removed_log_mean=float(log_ratio.mean()),
                removed_log_std=float(log_ratio.std()),
                removed_db_mean=float(DECIBEL * log_ratio.mean()), removed_db_std=float(DECIBEL * log_ratio.std()),
                pure_speckle_would_give=dict(removed_mean=1., removed_log_mean=float(log_mean_c),
                                             removed_log_std=0.50, removed_db_mean=float(DECIBEL * log_mean_c),
                                             removed_db_std=float(DECIBEL * 0.50)))


# ---------------------------------------------------------------- figure

def comparison_figure(path, raw, denoised, observed, roi, heading, origin=(0, 0), difference_span=6.):
    """Original, denoised and their dB difference: exactly one image pixel per radar sample.

    The first two panels share one dB range taken from the original inside the ROI (1st to
    99.5th percentile). The third shows 10*log10(original / denoised): 0 unchanged, positive
    darkened, negative brightened. Pictures are placed pixel by pixel, so nothing is
    resampled, and tick marks sit outside them. Returns the display range.
    """
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from roi_training.acceptance import INK, INK_MUTED, INK_SECONDARY, SURFACE

    with np.errstate(invalid='ignore', divide='ignore'):
        seen = np.asarray(observed, bool) & np.isfinite(raw) & (raw > speckle.EPS)
        solved = seen & np.isfinite(denoised) & (denoised > 0)
        before = np.ma.masked_where(~seen, 10 * np.log10(np.where(seen, raw, 1.)))
        after = np.ma.masked_where(~solved, 10 * np.log10(np.where(solved, denoised, 1.)))
    difference = np.ma.masked_where(~solved, before.filled(0.) - after.filled(0.))
    reference = before[np.asarray(roi, bool) & seen].compressed()
    if not len(reference):
        raise ValueError('The ROI has no observed sample to set the display range')
    low, high = (float(v) for v in np.percentile(reference, [1, 99.5]))
    high = max(high, low + 1e-6)
    rows, columns = raw.shape
    left, top, gap, bottom, dpi = 170, 96, 62, 86, 100
    right = max(250, 1500 - left - columns)       # room for the titles of narrow crops
    width, height = left + columns + right, top + 3 * rows + 2 * gap + bottom
    fonts = {'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
             'axes.unicode_minus': False}
    grey = plt.get_cmap('gray').copy()
    grey.set_bad('#d43f8d')
    diverging = LinearSegmentedColormap.from_list('removed', ['#1d5fb4', '#f4f4f1', '#c8501e'])
    diverging.set_bad('#d43f8d')
    x0, y0 = origin
    with plt.rc_context(fonts):
        # The small excess keeps float rounding from dropping the last pixel row or column.
        fig = plt.figure(figsize=((width + 0.01) / dpi, (height + 0.01) / dpi), dpi=dpi, facecolor=SURFACE)

        def panel(index, title, rgba, scale):
            y = bottom + (2 - index) * (rows + gap)
            fig.figimage(rgba, xo=left, yo=y, origin='upper')
            ax = fig.add_axes([left / width, y / height, columns / width, rows / height])
            ax.patch.set_alpha(0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xlim(x0 - 0.5, x0 + columns - 0.5)
            ax.set_ylim(y0 + rows - 0.5, y0 - 0.5)
            ax.set_title(title, loc='left', fontsize=10, color=INK, pad=6)
            ax.set_ylabel('行\n（向下\n更深）', rotation=0, ha='right', va='center', fontsize=9, color=INK_SECONDARY,
                          labelpad=12)
            ax.tick_params(labelsize=8, labelcolor=INK_SECONDARY, length=3, direction='out')
            side = fig.add_axes([(left + columns + 24) / width, y / height, 16 / width, rows / height])
            fig.colorbar(scale, cax=side).set_label('dB', rotation=0, labelpad=12, fontsize=9, color=INK_SECONDARY)
            side.tick_params(labelsize=8, labelcolor=INK_SECONDARY)
            return ax

        scale = ScalarMappable(Normalize(low, high), grey)
        panel(0, f'原图：10·log10(P)，显示范围 {low:.1f} 到 {high:.1f} dB', scale.to_rgba(before), scale)
        panel(1, f'去噪图：10·log10(P)，同一显示范围 {low:.1f} 到 {high:.1f} dB', scale.to_rgba(after), scale)
        scale = ScalarMappable(Normalize(-difference_span, difference_span), diverging)
        ax = panel(2, f'被去掉的部分：10·log10(原图 ÷ 去噪图)，显示范围 ±{difference_span:g} dB。'
                      '0 表示没变，正数（橙）是被压暗，负数（蓝）是被提亮', scale.to_rgba(difference), scale)
        ax.set_xlabel('沿轨方向的列（整幅雷达图里的坐标）', fontsize=9, color=INK_SECONDARY)
        fig.text(left / width, 1 - 30 / height, heading, ha='left', va='center', fontsize=12, fontweight='bold', color=INK)
        fig.text(left / width, 18 / height,
                 '洋红色是没有观测或没有估计的格子。纯斑点取分贝后均值约 −0.5 dB、起伏约 2.2 dB，第三幅整体略偏蓝是这个原因，'
                 '不代表画面被提亮。没有干净真值。', ha='left', va='center', fontsize=8, color=INK_MUTED)
        fig.savefig(path, dpi=dpi, facecolor=SURFACE)
        plt.close(fig)
    return dict(low_db=low, high_db=high, difference_span_db=float(difference_span),
                image_size=[int(width), int(height)], panel_origin_top_left=[int(left), int(top)])


# ---------------------------------------------------------------- command line

def _record_seed(seed, record_id):
    return int.from_bytes(hashlib.sha256(f'{seed}|{record_id}'.encode()).digest()[:8], 'little')


def run(checkpoint_path, tracks, out_dir, passes=8, seed=20261116, device='cuda', batch_size=16, progress=print):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    model, checkpoint = load_model(checkpoint_path, device)
    device = next(model.parameters()).device
    info = _checkpoint_info(checkpoint_path, checkpoint, passes)
    alpha, offset = float(info['alpha']), float(info['log_mean_c'])
    args = checkpoint['args']
    from roi_training.prepare import load_manifest
    manifest = load_manifest(args['manifest'], verify_files=False)
    by_track = {}
    for record in manifest['records']:
        by_track.setdefault(record['track_id'], []).append(record)
    for track in tracks:
        if track not in by_track:
            raise ValueError(f'Track is not in the training manifest: {track}')
        if by_track[track][0]['split'] != 'val':
            raise ValueError(f"Only validation tracks are processed here; {track} is {by_track[track][0]['split']}")
    fields = SpeckleFields(args['speckle_fields'], args['speckle_table'], args['manifest'],
                           {track: rows[0] for track, rows in by_track.items()})
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for track in tracks:
        source = fields.noise_track(track)
        field = fields.field(source)
        blocked = fields.blocked_columns(track)
        for record in by_track[track]:
            with np.load(record['npz_path'], allow_pickle=False) as z:
                raw = np.asarray(z['input_raw'], np.float32)
                valid, roi = np.asarray(z['valid_mask'], bool), np.asarray(z['roi_mask'], bool)
                bbox = np.asarray(z['bbox_xyxy_exclusive'], np.int64)
                bins = depth_bins(roi, bbox, z['region_x_range_exclusive'], z['top_row_original'], z['bottom_row_original'])
            record_seed = _record_seed(seed, record['id'])
            result = denoise_crop(raw, valid, field, model, device, alpha, offset, passes, record_seed,
                                  (args['patch_h'], args['patch_w']), batch_size=batch_size)
            denoised, observed = result['denoised'], result['observed']
            column_ok = ~blocked[int(bbox[0]):int(bbox[2])]
            judged = roi & observed & column_ok[None, :]
            stem = record['id'].replace('/', '_')
            np.savez_compressed(out_dir / f'{stem}.npz', input_raw=raw, denoised_power=denoised, observed=observed,
                                estimated=result['estimated'], roi_mask=roi, usable_columns=column_ok,
                                bbox_xyxy_exclusive=bbox)
            display = comparison_figure(
                out_dir / f'{stem}.png', raw, denoised, observed, judged,
                f"{record['id']}（验证集）：Noisier2Noise，第 {info['checkpoint_epoch']} 轮权重，K={passes}，α={alpha:g}",
                origin=(int(bbox[0]), int(bbox[1])))
            report = dict(record_id=record['id'], track_id=track, split=record['split'], noise_track=source,
                          crop_shape=list(raw.shape), bbox_xyxy_exclusive=bbox.tolist(), seed=record_seed,
                          tile_count=result['tile_count'], display=display,
                          observed_fraction=float(observed.mean()),
                          estimated_fraction_of_observed=float(result['estimated'][observed].mean()),
                          blocked_columns_in_crop=int((~column_ok).sum()),
                          roi=removed_statistics(raw, denoised, judged, offset),
                          **{key: removed_statistics(raw, denoised, judged & (bins == index), offset)
                             for index, key in enumerate(DEPTHS)},
                          context=removed_statistics(raw, denoised, observed & ~roi, offset))
            reports.append(report)
            progress(f"n2n inference: {record['id']}, {result['tile_count']} tiles x {passes} passes, "
                     f"ROI mean ratio {report['roi'].get('mean_ratio', float('nan')):.3f}")
    summary = dict(schema='radar_n2n_inference_v1', created_at=datetime.now(timezone.utc).isoformat(),
                   model=info, seed=seed, inference_source_sha256=sha256_file(__file__),
                   clean_ground_truth=False, statistics_are_changes_not_accuracy=True,
                   source_pixels_modified=False, flattened=False, smoothed=False, gain_applied=False,
                   display='10*log10(P) in dB, one image pixel per radar sample', records=reports)
    atomic_json(out_dir / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('run', help='denoise the ROI crops of validation tracks and draw the comparison')
    command.add_argument('--checkpoint', required=True)
    command.add_argument('--tracks', nargs='+', required=True)
    command.add_argument('--out_dir', required=True)
    command.add_argument('--passes', type=int, default=8, help='K, the number of averaged noisy passes')
    command.add_argument('--seed', type=int, default=20261116)
    command.add_argument('--batch_size', type=int, default=16)
    command.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    summary = run(args.checkpoint, args.tracks, args.out_dir, args.passes, args.seed, args.device, args.batch_size)
    print(json.dumps(dict(out_dir=str(args.out_dir), records=len(summary['records']), passes=args.passes,
                          roi_mean_ratio=[r['roi'].get('mean_ratio') for r in summary['records']]), ensure_ascii=False))


if __name__ == '__main__':
    main()
