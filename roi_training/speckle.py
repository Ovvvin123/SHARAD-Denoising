"""Measured speckle from each track's bottom band (step 2 of docs/n2n_plan.md).

Multi-look radar power fluctuates in proportion to its brightness, so in the log
domain the native noise is additive and has a fixed size. This module turns the
bottom 10% of a track (the project's noise source, still an assumption) into
centred log-speckle that later steps add to ln(power):

    g  = b / F          b: bottom-band power, F: along-track noise floor
    M0 = ln g - c       c = E[ln g] over the usable cells, about -0.12

Cells that are not a sample of the native noise are left out:
  * non-finite cells and zero fill (<= EPS);
  * dim columns: stripes that fade to less than DIM_FRACTION of the track's usual
    noise level without reaching zero (seen 10-20 dB down);
  * GUARD columns either side of every data gap or dim stripe: the fill fades in
    over about 24 columns and the log fluctuation there is 0.65-0.75 instead of 0.50;
  * GUARD columns at both ends of the track: fewer looks, log fluctuation up to 0.62;
  * bright anomalies: 8 x 8 windows whose mean exceeds twice the floor, with a
    margin of 8 cells;
  * guarded ROI cells (roi_training.dataset.read_background).

F only normalises the noise sample. The radar data themselves are not rescaled,
flattened, smoothed or gained here, and nothing in this module is a denoiser.

Command line (use a new output directory every time):
  python -m roi_training.speckle qc --manifest runs/roi_icebody_v1_data/manifest.json --out_dir runs/n2n_speckle_v1
  python -m roi_training.speckle figure --manifest ... --track S_05007501 --out outputs/.../S_05007501.png
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'radar_speckle_table_v1'
EPS = 1e-7                                   # at or below this a sample is zero fill, not an observation
BOTTOM_RATIO = 0.10
GUARD = 32                                   # columns masked beside a data gap and at both track ends
GAP_FRACTION = 0.01                          # a column is a gap column when this share of its cells is invalid
DIM_FRACTION = 0.5                           # a column is dim below this share of the track's median column level
FLOOR_WIDTH = 65                             # columns of the along-track running mean
ANOMALY_SIZE, ANOMALY_FACTOR, ANOMALY_MARGIN = 8, 2.0, 8
BLOCK = (176, 256)                           # training patch; block statistics refer to this size
C_RANGE, STD_RANGE = (-0.14, -0.11), (0.49, 0.55)   # pass limits of docs/n2n_plan.md
REASONS = ('used', 'invalid_data', 'gap_guard', 'track_end', 'bright_anomaly', 'roi_guard', 'dim_columns')
USED, INVALID_DATA, GAP_GUARD, TRACK_END, BRIGHT_ANOMALY, ROI_GUARD, DIM_COLUMNS = range(7)
PROBLEM_LABELS = dict(c_out_of_range='c 超出范围', log_std_out_of_range='对数起伏超出范围',
                      no_full_block='取不出完整的一块噪声', no_speckle_field='读不出噪声')
QC_COLUMNS = ('track_id', 'split', 'status', 'problems', 'substitute', 'rows', 'columns', 'c', 'log_std', 'skew',
              'used_fraction', 'invalid_data_fraction', 'gap_guard_fraction', 'track_end_fraction',
              'bright_anomaly_fraction', 'roi_guard_fraction', 'dim_columns_fraction', 'gap_columns', 'dim_columns', 'anomaly_peak', 'floor_median',
              'floor_p95_over_p5', 'top60_over_bottom60', 'corr_along_track', 'corr_vertical', 'column_mean_std',
              'row_mean_std', 'full_block_fraction', 'block_used_median')


# ---------------------------------------------------------------- the speckle field

def running_mean(values, width):
    """Centred running mean with edge padding; ``width`` is odd."""
    values = np.asarray(values, np.float64)
    if width % 2 != 1:
        raise ValueError('running_mean needs an odd width')
    padded = np.pad(values, width // 2, mode='edge')
    return np.convolve(padded, np.ones(width) / width, mode='valid')


def _window_sums(values, height, width):
    """Sum of every height x width window; result[y, x] covers values[y:y+height, x:x+width]."""
    total = np.zeros((values.shape[0] + 1, values.shape[1] + 1), np.float64)
    np.cumsum(np.cumsum(values, axis=0, dtype=np.float64), axis=1, out=total[1:, 1:])
    return total[height:, width:] - total[:-height, width:] - total[height:, :-width] + total[:-height, :-width]


def _widen(columns, reach):
    """Mark every column within ``reach`` of a marked column."""
    return np.convolve(columns.astype(np.int64), np.ones(2 * reach + 1, np.int64), mode='same') > 0


def _floor(power, valid):
    """Along-track noise floor: column mean over valid cells, bridged over poor columns, then smoothed."""
    count = valid.sum(axis=0)
    enough = count >= 0.5 * valid.shape[0]
    if enough.sum() < FLOOR_WIDTH:
        raise ValueError('Too few usable bottom-band columns')
    level = np.where(valid, power, 0.).sum(axis=0) / np.maximum(count, 1)
    columns = np.arange(valid.shape[1])
    return running_mean(np.interp(columns, columns[enough], level[enough]), FLOOR_WIDTH)


def _bright(relative, valid):
    """Cells inside or within ANOMALY_MARGIN of an 8 x 8 window whose valid mean exceeds ANOMALY_FACTOR.

    Returns the mask and the largest window mean (relative to the floor).
    """
    size, margin = ANOMALY_SIZE, ANOMALY_MARGIN
    count = _window_sums(valid, size, size)
    mean = _window_sums(np.where(valid, relative, 0.), size, size) / np.maximum(count, 1)
    judged = count >= size * size / 2
    hot = judged & (mean > ANOMALY_FACTOR)
    reach = size + margin - 1
    padded = np.pad(hot, reach).astype(np.float64)
    marked = _window_sums(padded, size + 2 * margin, size + 2 * margin) > 0.5
    return marked, float(mean[judged].max()) if judged.any() else 0.


def speckle_field(band, usable=None):
    """Centred log-speckle of one bottom band.

    ``band`` is power, rows x columns. ``usable`` optionally removes further cells
    (the guarded ROI). Returns a dict:
      values  float32, M0 = ln(b / F) - c on valid cells and 0 elsewhere
      valid   bool, cells that are a sample of the native noise
      reason  uint8 index into REASONS for every cell
      c       float, mean of ln(b / F) over the valid cells
      floor   float64 per column, F
    """
    band = np.asarray(band, np.float64)
    if band.ndim != 2 or band.shape[0] < ANOMALY_SIZE or band.shape[1] < 2 * GUARD + FLOOR_WIDTH:
        raise ValueError('Bottom band is too small for a speckle field')
    with np.errstate(invalid='ignore'):
        observed = np.isfinite(band) & (band > EPS)
    reason = np.zeros(band.shape, np.uint8)
    if usable is not None:
        usable = np.asarray(usable, bool)
        if usable.shape != band.shape:
            raise ValueError('usable mask differs from the band shape')
        reason[~usable] = ROI_GUARD
    gap = (1. - observed.mean(axis=0)) >= GAP_FRACTION
    if gap.all():
        raise ValueError('Bottom band has no observed column')
    power = np.where(observed, band, 0.)
    level = power.sum(axis=0) / np.maximum(observed.sum(axis=0), 1)
    dim = ~gap & (level < DIM_FRACTION * np.median(level[~gap]))
    ends = np.zeros(band.shape[1], bool)
    ends[:GUARD] = ends[-GUARD:] = True
    reason[:, ends] = TRACK_END
    reason[:, _widen(gap | dim, GUARD)] = GAP_GUARD
    reason[:, dim] = DIM_COLUMNS
    reason[~observed] = INVALID_DATA
    peak = 0.
    for _ in range(2):                       # the second pass uses a floor freed from the first anomalies
        valid = reason == USED
        floor = _floor(power, valid)
        marked, window_peak = _bright(power / floor, valid)
        reason[marked & valid] = BRIGHT_ANOMALY
        peak = max(peak, window_peak)
    valid = reason == USED
    floor = _floor(power, valid)
    log_ratio = np.log(np.where(valid, power / floor, 1.))
    c = float(log_ratio[valid].mean())
    values = np.where(valid, log_ratio - c, 0.).astype(np.float32)
    return dict(values=values, valid=valid, reason=reason, c=c, floor=floor, anomaly_peak=peak,
                gap_columns=int(gap.sum()), dim_columns=int(dim.sum()))


def field_statistics(field, block=BLOCK):
    """Per-track quality numbers of a speckle field."""
    values, valid, reason = field['values'].astype(np.float64), field['valid'], field['reason']
    sample = values[valid]
    std = float(sample.std())
    stats = dict(rows=int(valid.shape[0]), columns=int(valid.shape[1]), c=field['c'], log_std=std,
                 skew=float(np.mean(sample ** 3) / std ** 3), gap_columns=field['gap_columns'],
                 dim_columns=field['dim_columns'],
                 anomaly_peak=field['anomaly_peak'], floor_median=float(np.median(field['floor'])),
                 floor_p95_over_p5=float(np.percentile(field['floor'], 95) / np.percentile(field['floor'], 5)))
    for index, name in enumerate(REASONS):
        stats[f'{name}_fraction'] = float(np.mean(reason == index))

    def correlation(a, b, both):
        return float(np.mean(a[both] * b[both]) / std ** 2) if both.any() else None

    stats['corr_along_track'] = correlation(values[:, 1:], values[:, :-1], valid[:, 1:] & valid[:, :-1])
    stats['corr_vertical'] = correlation(values[1:], values[:-1], valid[1:] & valid[:-1])
    relative = np.where(valid, np.exp(values + field['c']), 0.)
    top, bottom = np.s_[:60], np.s_[-60:]
    stats['top60_over_bottom60'] = (
        float((relative[top].sum() / valid[top].sum()) / (relative[bottom].sum() / valid[bottom].sum()))
        if valid[top].any() and valid[bottom].any() else None)
    for name, axis in (('column_mean_std', 0), ('row_mean_std', 1)):
        count = valid.sum(axis=axis)
        full = count >= 0.9 * valid.shape[axis]
        stats[name] = float((values.sum(axis=axis)[full] / count[full]).std()) if full.sum() > 1 else None
    height, width = block
    if valid.shape[0] >= height and valid.shape[1] >= width:
        share = _window_sums(valid, height, width) / (height * width)
        stats['full_block_fraction'] = float(np.mean(share > 1 - 1e-9))
        stats['block_used_median'] = float(np.median(share))
    else:
        stats['full_block_fraction'], stats['block_used_median'] = 0., None
    return stats


def qc_problems(stats):
    """Why a track's own speckle should not be used; an empty list means it passes."""
    problems = []
    if not C_RANGE[0] <= stats['c'] <= C_RANGE[1]:
        problems.append('c_out_of_range')
    if not STD_RANGE[0] <= stats['log_std'] <= STD_RANGE[1]:
        problems.append('log_std_out_of_range')
    if stats['full_block_fraction'] <= 0:    # too narrow to supply one fully measured training block
        problems.append('no_full_block')
    return problems


def sample_block(field, shape, rng, need=None, tries=32):
    """One contiguous block of measured log-speckle: never flipped, rescaled or resampled.

    ``need`` marks the cells that matter (for example the ROI of a training patch).
    Up to ``tries`` random positions are drawn and the one covering most needed cells
    is kept, stopping early at full cover. Returns (values, valid, [row, column,
    height, width]) with arrays zero-padded to ``shape`` when the band is smaller;
    row and column are relative to the band.
    """
    height, width = map(int, shape)
    need = np.ones((height, width), bool) if need is None else np.asarray(need, bool)
    if need.shape != (height, width):
        raise ValueError('need mask differs from the requested shape')
    rows, columns = field['valid'].shape
    h, w = min(height, rows), min(width, columns)
    best = None
    for _ in range(tries):
        y, x = int(rng.integers(rows - h + 1)), int(rng.integers(columns - w + 1))
        valid = np.zeros((height, width), bool)
        valid[:h, :w] = field['valid'][y:y + h, x:x + w]
        score = int(np.count_nonzero(valid & need))
        if best is None or score > best[0]:
            best = (score, y, x, valid)
        if np.all(valid[need]):
            break
    score, y, x, valid = best
    if score == 0:
        raise ValueError('Measured speckle has no valid overlap with the requested cells')
    values = np.zeros((height, width), np.float32)
    values[:h, :w] = field['values'][y:y + h, x:x + w]
    return values, valid, [y, x, h, w]


# ---------------------------------------------------------------- reading tracks

def read_speckle(record, bottom_ratio=BOTTOM_RATIO):
    """Speckle field of a manifest record's track; ``row0`` is the band's first row in the radargram."""
    from roi_training.dataset import read_background
    _, outside_roi, row0, _ = read_background(record, bottom_ratio)
    mapped = np.memmap(record['source_img'], mode='r', dtype='<f4', shape=tuple(record['original_shape']))
    band = np.array(mapped[row0:, :], dtype=np.float64)
    del mapped
    field = speckle_field(band, usable=outside_roi | ~np.isfinite(band))
    field['row0'] = int(row0)
    return field


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def track_records(manifest_path):
    """One record per track of a frozen ROI manifest (every record lists all regions of its track)."""
    from roi_training.prepare import load_manifest
    manifest = load_manifest(manifest_path, verify_files=False)
    by_track = {}
    for record in manifest['records']:
        by_track.setdefault(record['track_id'], record)
    return by_track


def qc_track(record):
    """Quality row of one track. A track that cannot give a field is reported, not skipped."""
    row = dict(track_id=record['track_id'], split=record['split'])
    try:
        row.update(field_statistics(read_speckle(record)))
    except ValueError as error:
        row.update(status='unusable', problems=['no_speckle_field'], error=str(error))
        return row
    row['problems'] = qc_problems(row)
    row['status'] = 'substitute' if row['problems'] else 'own'
    return row


def assign_substitutes(rows, seed=20261116):
    """Give every failing track a fixed passing track of the same split to borrow speckle from."""
    donors = {}
    for row in rows:
        if row['status'] == 'own':
            donors.setdefault(row['split'], []).append(row['track_id'])
    for row in rows:
        row['substitute'] = None
        if row['status'] == 'own':
            continue
        pool = sorted(donors.get(row['split'], []))
        if not pool:
            raise ValueError(f"No passing track in split {row['split']} to borrow speckle from")
        digest = hashlib.sha256(f"{seed}|{row['track_id']}".encode()).digest()
        row['substitute'] = pool[int.from_bytes(digest[:8], 'little') % len(pool)]
    return rows


def build_table(rows, manifest_path, seed=20261116):
    """The frozen description later steps read: the bias constant c and which track supplies whose speckle."""
    rows = assign_substitutes(sorted(rows, key=lambda row: row['track_id']), seed)
    own = [row for row in rows if row['split'] == 'train' and row['status'] == 'own']
    if not own:
        raise ValueError('No passing training track: cannot fix the log-mean constant')
    weights = np.array([row['used_fraction'] * row['rows'] * row['columns'] for row in own])
    values = np.array([row['c'] for row in own])
    return dict(
        schema=SCHEMA, created_at=datetime.now(timezone.utc).isoformat(),
        manifest=str(Path(manifest_path)), manifest_sha256=_file_sha256(manifest_path),
        speckle_source_sha256=_file_sha256(__file__),
        parameters=dict(eps=EPS, bottom_ratio=BOTTOM_RATIO, guard_columns=GUARD, gap_fraction=GAP_FRACTION,
                        dim_fraction=DIM_FRACTION,
                        floor_width=FLOOR_WIDTH, anomaly_size=ANOMALY_SIZE, anomaly_factor=ANOMALY_FACTOR,
                        anomaly_margin=ANOMALY_MARGIN, c_range=list(C_RANGE), log_std_range=list(STD_RANGE),
                        block=list(BLOCK), substitute_seed=seed),
        log_mean_c=float(values.mean()), log_mean_c_fitted_on='train tracks that pass, one value per track',
        log_mean_c_cell_weighted=float(np.average(values, weights=weights)),
        log_std_train_median=float(np.median([row['log_std'] for row in own])),
        counts={split: dict(Counter(row['status'] for row in rows if row['split'] == split))
                for split in ('train', 'val', 'test')},
        tracks={row['track_id']: dict(split=row['split'], status=row['status'], problems=row['problems'],
                                      substitute=row['substitute'], c=row.get('c'), log_std=row.get('log_std'))
                for row in rows})


def load_table(path, manifest_path=None):
    table = json.loads(Path(path).read_text(encoding='utf-8'))
    if table.get('schema') != SCHEMA:
        raise ValueError('Unsupported speckle table')
    if manifest_path is not None and _file_sha256(manifest_path) != table['manifest_sha256']:
        raise ValueError('Speckle table was built for a different manifest')
    return table


def noise_track(table, track_id):
    """The track whose bottom band supplies speckle for ``track_id``."""
    entry = table['tracks'][track_id]
    return track_id if entry['status'] == 'own' else entry['substitute']


# ---------------------------------------------------------------- reports

def _percentiles(values, points=(1, 5, 50, 95, 99)):
    return [float(v) for v in np.percentile(values, points)]


def markdown_summary(rows, table):
    measured = [row for row in rows if row['status'] != 'unusable']
    lines = ['# 实测斑点噪声：逐轨质检', '',
             f"清单：`{table['manifest']}`（sha256 `{table['manifest_sha256'][:16]}…`）。",
             f"每条轨迹取最底部 {BOTTOM_RATIO:.0%} 的行作为噪声带，共 {len(rows)} 条轨迹。", '',
             '## 通过情况', '',
             f"通过标准：c 在 {C_RANGE[0]} 到 {C_RANGE[1]}，对数起伏在 {STD_RANGE[0]} 到 {STD_RANGE[1]}，"
             f"并且噪声带里至少能取出一块完整的 {BLOCK[0]}×{BLOCK[1]} 噪声。没有通过的轨迹借用同一划分里另一条轨迹的噪声。", '',
             '| 划分 | 轨迹 | 用自己的噪声 | 借用别的轨迹 | 读不出噪声 |', '|---|---:|---:|---:|---:|']
    for split, name in (('train', '训练'), ('val', '验证'), ('test', '测试')):
        count = table['counts'][split]
        lines.append(f"| {name} | {sum(count.values())} | {count.get('own', 0)} | {count.get('substitute', 0)} "
                     f"| {count.get('unusable', 0)} |")
    lines += ['', '## 三个统计量的分布（全部轨迹）', '',
              '| 统计量 | 1% | 5% | 中位数 | 95% | 99% | 最小 | 最大 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, name, digits in (('c', 'c（对数均值）', 4), ('log_std', '对数起伏', 3), ('skew', '偏度', 2)):
        values = np.array([row[key] for row in measured])
        cells = [f'{v:.{digits}f}' for v in (*_percentiles(values), values.min(), values.max())]
        lines.append(f"| {name} | " + ' | '.join(cells) + ' |')
    lines += ['', f"推理时用的常数 c = {table['log_mean_c']:.4f}（只用通过的训练轨迹，每条轨迹一个值取平均；"
                  f"按像素加权是 {table['log_mean_c_cell_weighted']:.4f}）。换回功率时相当于乘以 "
                  f"{np.exp(-table['log_mean_c']):.3f}。", '',
              '## 噪声带里被屏蔽的部分', '',
              '| 原因 | 涉及轨迹 | 占噪声带的比例：中位数 | 95% | 最大 |', '|---|---:|---:|---:|---:|']
    labels = dict(invalid_data='缺测或补零', dim_columns=f'变暗的竖条（不到正常亮度的 {DIM_FRACTION:.0%}）',
                  gap_guard=f'缺口和暗条两侧各 {GUARD} 列', track_end=f'轨迹两端各 {GUARD} 列',
                  bright_anomaly='亮斑及周围 8 格', roi_guard='离冰层选区太近')
    for key, name in labels.items():
        values = np.array([row[f'{key}_fraction'] for row in measured])
        lines.append(f"| {name} | {int((values > 0).sum())} | {np.median(values):.2%} | {np.percentile(values, 95):.2%} "
                     f"| {values.max():.2%} |")
    used = np.array([row['used_fraction'] for row in measured])
    full = np.array([row['full_block_fraction'] for row in measured])
    lines += ['', f"留下可用的比例：中位数 {np.median(used):.1%}，最小 {used.min():.1%}。",
              f"随机取一块 {BLOCK[0]}×{BLOCK[1]} 的噪声，整块都可用的概率：中位数 {np.median(full):.0%}，"
              f"5% 分位 {np.percentile(full, 5):.0%}，最小 {full.min():.0%}。", '']
    lines += ['## 噪声的空间结构（各轨迹的中位数）', '',
              '| 量 | 中位数 | 1% | 99% |', '|---|---:|---:|---:|']
    for key, name in (('corr_vertical', '上下相邻两格的相关系数'), ('corr_along_track', '沿轨相邻两列的相关系数'),
                      ('column_mean_std', '各列均值的起伏（竖条纹的大小）'), ('row_mean_std', '各行均值的起伏（横条纹的大小）'),
                      ('top60_over_bottom60', '噪声带上 60 行与下 60 行的亮度比'),
                      ('floor_p95_over_p5', '背景亮度沿轨的变化（95% 分位 ÷ 5% 分位）')):
        values = np.array([row[key] for row in measured if row[key] is not None])
        if not len(values):
            lines.append(f'| {name} | — | — | — |')
            continue
        low, middle, high = np.percentile(values, [1, 50, 99])
        lines.append(f'| {name} | {middle:.3f} | {low:.3f} | {high:.3f} |')
    lines += ['', '斑点不是逐格独立的：上下相邻的格子高度相关。取样时取连续的整块、不翻转，就是为了原样保留这种结构。', '']
    failing = [row for row in rows if row['status'] != 'own']
    lines += ['## 没有通过的轨迹', '']
    if failing:
        lines += ['| 轨迹 | 划分 | c | 对数起伏 | 原因 | 借用 |', '|---|---|---:|---:|---|---|']
        for row in failing:
            numbers = (f"{row['c']:.4f} | {row['log_std']:.3f}" if 'c' in row else '— | —')
            lines.append(f"| {row['track_id']} | {row['split']} | {numbers} "
                         f"| {'、'.join(PROBLEM_LABELS.get(p, p) for p in row['problems'])} | {row['substitute']} |")
    else:
        lines.append('没有。')
    lines += ['', '## 口径', '',
              '- 这里只是把噪声带整理成可以加到对数功率上的噪声样本，没有训练，也没有评估任何模型。',
              '- “底部 10% 能代表冰层里的原生噪声”仍是假设，这份质检只说明噪声带自身干净、统计量稳定。',
              '- 常数 c 只用训练轨迹确定；验证和测试轨迹只做了同样的读取和统计，没有据此调任何参数。']
    return '\n'.join(lines)


def plot_histograms(path, rows, table):
    """Distribution of c, log fluctuation and skewness over tracks; every number is also in the CSV."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from roi_training.acceptance import AXIS, BAND, GRID, INK, INK_MUTED, INK_SECONDARY, SURFACE

    measured = [row for row in rows if row['status'] != 'unusable']
    panels = (('c', 'c：ln(b÷F) 的均值', C_RANGE, 0.001), ('log_std', '对数起伏：ln(b÷F) 的标准差', STD_RANGE, 0.002),
              ('skew', '偏度', None, 0.005))
    fonts = {'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
             'axes.unicode_minus': False}
    with plt.rc_context(fonts):
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6), facecolor=SURFACE)
        for ax, (key, title, limits, step) in zip(axes, panels):
            values = np.array([row[key] for row in measured])
            low, high = values.min(), values.max()
            if limits:
                low, high = min(low, limits[0]), max(high, limits[1])
                ax.axvspan(*limits, color=BAND, linewidth=0, zorder=0)
            edges = np.arange(np.floor(low / step) * step - step, high + 2 * step, step)
            ax.hist(values, bins=edges, color='#2a78d6', rwidth=0.86, zorder=2)
            outside = int(np.sum((values < limits[0]) | (values > limits[1]))) if limits else None
            note = f'{len(values)} 条轨迹，中位数 {np.median(values):.3f}'
            if limits:
                note += f'；范围外 {outside} 条'
            ax.set_title(title, loc='left', fontsize=10, color=INK, pad=22)
            ax.text(0, 1.03, note, transform=ax.transAxes, fontsize=8.5, color=INK_SECONDARY, ha='left', va='bottom')
            ax.set_facecolor(SURFACE)
            ax.grid(axis='y', color=GRID, linewidth=0.75)
            ax.set_axisbelow(True)
            for side in ('top', 'right', 'left'):
                ax.spines[side].set_visible(False)
            ax.spines['bottom'].set_color(AXIS)
            ax.tick_params(axis='both', length=0, labelsize=8.5, labelcolor=INK_SECONDARY)
        axes[0].set_ylabel('轨迹数', rotation=0, ha='right', va='center', fontsize=9, color=INK_SECONDARY, labelpad=8)
        fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.17, wspace=0.16)
        fig.suptitle('各轨迹底部噪声带的斑点统计', x=0.07, y=0.975, ha='left', fontsize=12, fontweight='bold', color=INK)
        fig.text(0.07, 0.03, f'浅色带是通过范围。b 是噪声带的功率，F 是沿轨平滑后的背景亮度。常数 c 取训练轨迹的平均：'
                             f"{table['log_mean_c']:.4f}。", fontsize=8, color=INK_MUTED, ha='left', va='bottom')
        fig.savefig(path, dpi=200, facecolor=SURFACE)
        plt.close(fig)


def plot_band(path, record, span_db=10.):
    """Bottom band, what was masked and the resulting speckle: exactly one image pixel per radar sample.

    Brightness is 10*log10(P) in dB (project rule); the range is written on the figure.
    Pictures are placed pixel by pixel (figimage), so nothing is resampled, and the
    tick marks sit outside them.
    """
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.patches import Patch
    from roi_training.acceptance import INK, INK_SECONDARY, SURFACE

    field = read_speckle(record)
    mapped = np.memmap(record['source_img'], mode='r', dtype='<f4', shape=tuple(record['original_shape']))
    band = np.array(mapped[field['row0']:, :], dtype=np.float64)
    del mapped
    with np.errstate(invalid='ignore'):
        observed = np.isfinite(band) & (band > EPS)
    decibel = np.ma.masked_where(~observed, 10 * np.log10(np.where(observed, band, 1.)))
    centre = 10 * np.log10(np.median(field['floor']))
    low, high = centre - span_db, centre + span_db
    speckle = np.ma.masked_where(~field['valid'], field['values'] * 10 / np.log(10))
    rows, columns = band.shape
    left, right, top, gap, bottom, dpi = 170, 250, 70, 62, 56, 100
    width, height = left + columns + right, top + 3 * rows + 2 * gap + bottom
    fonts = {'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
             'axes.unicode_minus': False}
    reason_colours = ['#f4f4f1', '#0b0b0b', '#eb6834', '#2a78d6', '#d43f8d', '#1baf7a', '#6b4fbb']
    reason_labels = ['用作噪声样本', '缺测或补零', f'缺口和暗条两侧 {GUARD} 列', f'轨迹两端 {GUARD} 列', '亮斑及周围 8 格',
                     '离冰层选区太近', '变暗的竖条']
    grey = plt.get_cmap('gray').copy()
    grey.set_bad('#d43f8d')
    with plt.rc_context(fonts):
        # The small excess keeps float rounding from dropping the last pixel row or column.
        fig = plt.figure(figsize=((width + 0.01) / dpi, (height + 0.01) / dpi), dpi=dpi, facecolor=SURFACE)

        def panel(index, title, rgba, scale=None):
            y = bottom + (2 - index) * (rows + gap)
            fig.figimage(rgba, xo=left, yo=y, origin='upper')
            ax = fig.add_axes([left / width, y / height, columns / width, rows / height])
            ax.patch.set_alpha(0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xlim(-0.5, columns - 0.5)
            ax.set_ylim(rows - 0.5, -0.5)
            ax.set_title(title, loc='left', fontsize=10, color=INK, pad=6)
            ax.set_ylabel('噪声带内\n的行', rotation=0, ha='right', va='center', fontsize=9, color=INK_SECONDARY,
                          labelpad=12)
            ax.tick_params(labelsize=8, labelcolor=INK_SECONDARY, length=3, direction='out')
            if scale is not None:
                side = fig.add_axes([(left + columns + 24) / width, y / height, 16 / width, rows / height])
                fig.colorbar(scale, cax=side).set_label('dB', rotation=0, labelpad=12, fontsize=9, color=INK_SECONDARY)
                side.tick_params(labelsize=8, labelcolor=INK_SECONDARY)
            return ax, y

        scale = ScalarMappable(Normalize(low, high), grey)
        panel(0, f"{record['track_id']}（{record['split']}）底部噪声带：第 {field['row0']} 行起，"
                 f"10·log10(P)，显示范围 {low:.1f} 到 {high:.1f} dB；洋红色是缺测或补零",
              scale.to_rgba(decibel), scale)
        _, y = panel(1, '哪些格子用作噪声样本，哪些被屏蔽', ListedColormap(reason_colours)(field['reason'].astype(int)))
        present = [index for index in range(len(REASONS)) if np.any(field['reason'] == index)]
        fig.legend(handles=[Patch(facecolor=reason_colours[i], edgecolor='#c3c2b7', label=reason_labels[i])
                            for i in present],
                   loc='center left', bbox_to_anchor=((left + columns + 20) / width, (y + rows / 2) / height),
                   frameon=False, fontsize=8.5, labelcolor=INK_SECONDARY, borderaxespad=0)
        scale = ScalarMappable(Normalize(-span_db, span_db), grey)
        ax, _ = panel(2, f"得到的斑点样本：10·log10(b÷F) 减去均值，显示范围 ±{span_db:.0f} dB"
                         f"（c = {field['c']:.4f}，洋红色是被屏蔽的格子）", scale.to_rgba(speckle), scale)
        ax.set_xlabel('沿轨方向的列', fontsize=9, color=INK_SECONDARY)
        fig.savefig(path, dpi=dpi, facecolor=SURFACE)
        plt.close(fig)
    return field


# ---------------------------------------------------------------- command line

def _write_json(path, payload):
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False) + '\n',
                          encoding='utf-8', newline='\n')


def write_qc(out_dir, rows, table):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'speckle_qc.csv', 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=QC_COLUMNS, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, 'problems': ';'.join(row['problems'])})
    _write_json(out_dir / 'speckle_table.json', table)
    (out_dir / 'summary.md').write_text(markdown_summary(rows, table) + '\n', encoding='utf-8', newline='\n')
    try:
        plot_histograms(out_dir / 'histograms.png', rows, table)
    except ImportError as error:
        print(f'speckle: histogram skipped ({error})')


def run_qc(manifest_path, out_dir, workers=0, progress=print):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    records = [record for _, record in sorted(track_records(manifest_path).items())]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(qc_track, records, chunksize=16))
    else:
        rows = []
        for index, record in enumerate(records, 1):
            rows.append(qc_track(record))
            if index % 200 == 0:
                progress(f'speckle: {index}/{len(records)} tracks')
    table = build_table(rows, manifest_path)
    rows = sorted(rows, key=lambda row: row['track_id'])
    write_qc(out_dir, rows, table)
    return rows, table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    qc = commands.add_parser('qc', help='per-track speckle statistics and the frozen speckle table')
    qc.add_argument('--out_dir', required=True)
    qc.add_argument('--workers', type=int, default=0)
    figure = commands.add_parser('figure', help='native-resolution picture of one bottom band and its mask')
    figure.add_argument('--track', required=True)
    figure.add_argument('--out', required=True)
    for sub in (qc, figure):
        sub.add_argument('--manifest', required=True)
    args = parser.parse_args(argv)
    if args.command == 'qc':
        rows, table = run_qc(args.manifest, args.out_dir, args.workers)
        print(json.dumps(dict(out_dir=str(args.out_dir), tracks=len(rows), counts=table['counts'],
                              log_mean_c=table['log_mean_c']), ensure_ascii=False))
        return
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    record = track_records(args.manifest)[args.track]
    if record['split'] == 'test':
        parser.error('Test tracks are not used for example figures')
    out.parent.mkdir(parents=True, exist_ok=True)
    field = plot_band(out, record)
    print(json.dumps(dict(out=str(out), track=args.track, c=field['c']), ensure_ascii=False))


if __name__ == '__main__':
    main()
