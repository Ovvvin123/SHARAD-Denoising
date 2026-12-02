"""Plot the training curves of an ROI run. Safe to use while the run is still training.

All metrics compare with the noisy reference after added noise, not with clean data.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch

from experiment_utils import atomic_json

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ('train_weighted_loss', 'train_selection_loss', 'val_weighted_loss', 'val_selection_loss')


def _json_if_exists(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def _number(value):
    if value is None or str(value).strip().lower() in ('', 'none', 'null'):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def read_log(path):
    """Read the training log, skipping a half-written last row."""
    path = Path(path)
    rows, rejected = [], []
    if not path.exists():
        return rows, rejected
    # read the file once; training may append to it in the meantime
    text = path.read_text(encoding='utf-8-sig')
    if not text.strip():
        return rows, rejected
    reader = csv.DictReader(text.splitlines())
    if not reader.fieldnames or any(k not in reader.fieldnames for k in ('epoch', *REQUIRED)):
        raise ValueError('CSV does not have the ROI training metric schema')
    previous = 0
    for line, raw in enumerate(reader, 2):
        if None in raw or any(value is None for value in raw.values()):
            rejected.append(dict(line=line, reason='Incomplete or malformed CSV row'))
            continue
        row = {key: _number(value) for key, value in raw.items()}
        epoch = row.get('epoch')
        if epoch is None or epoch < 1 or not epoch.is_integer():
            rejected.append(dict(line=line, reason='Invalid epoch number'))
            continue
        if any(row.get(key) is None or row[key] < 0 for key in REQUIRED):
            rejected.append(dict(line=line, epoch=int(epoch), reason='Missing/nonfinite/negative required loss'))
            continue
        epoch = int(epoch)
        if epoch <= previous:
            raise ValueError('CSV epoch numbers must be strictly increasing without duplicates')
        previous = epoch
        row['epoch'] = epoch
        rows.append(row)
    return rows, rejected


def _checkpoint_info(path):
    if not path.is_file():
        return dict(present=False, epoch=None, selection_loss=None)
    # mmap on CPU: only the scalar metadata is needed and the GPU may be busy training
    checkpoint = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    if checkpoint.get('pipeline') != 'roi_training_v1':
        raise ValueError('Expected an ROI checkpoint')
    epoch = _number(checkpoint.get('epoch'))
    loss = _number(checkpoint.get('best_selection_loss'))
    if epoch is None or epoch < 1 or not epoch.is_integer() or loss is None:
        raise ValueError('Invalid best-checkpoint scalar metadata')
    return dict(present=True, epoch=int(epoch), selection_loss=loss)


def _change_percent(value, baseline):
    return 100. * (value-baseline) / baseline if value is not None and baseline is not None and baseline > 0 else None


def _against_identity(row, group):
    values = {key: row.get(f'val_{group}_{key}') for key in
              ('loss', 'identity_loss', 'mae', 'identity_mae', 'rmse', 'identity_rmse', 'pixels')}
    for metric in ('loss', 'mae', 'rmse'):
        change = _change_percent(values[metric], values['identity_'+metric])
        values[metric+'_reduction_percent_vs_identity'] = -change if change is not None else None
    return values


def _epoch_summary(row):
    return dict(epoch=row['epoch'], train_weighted_loss=row['train_weighted_loss'],
        val_weighted_loss=row['val_weighted_loss'], train_selection_loss=row['train_selection_loss'],
        val_selection_loss=row['val_selection_loss'],
        train_val_weighted_gap=row['val_weighted_loss']-row['train_weighted_loss'],
        train_val_selection_gap=row['val_selection_loss']-row['train_selection_loss'],
        roi=_against_identity(row, 'roi'),
        shallow=_against_identity(row, 'shallow'), middle=_against_identity(row, 'middle'),
        deep=_against_identity(row, 'deep'),
        vertical_gradient_mae=row.get('val_vertical_gradient_mae'),
        vertical_gradient_identity_mae=row.get('val_vertical_gradient_identity_mae'))


def summarize_run(run_dir):
    """JSON-safe summary plus the log rows; also works for an unfinished run."""
    run_dir = Path(run_dir).resolve()
    args = _json_if_exists(run_dir/'train_args.json') or {}
    marker = _json_if_exists(run_dir/'training_complete.json')
    rows, rejected = read_log(run_dir/'train_log.csv')
    planned_value = _number(args.get('epochs'))
    planned = int(planned_value) if planned_value is not None and planned_value >= 1 and planned_value.is_integer() else None
    epochs = [r['epoch'] for r in rows]
    expected = set(range(1, (planned or max(epochs, default=0))+1))
    missing = sorted(expected-set(epochs))
    excess = sorted(set(epochs)-expected)
    best = min(rows, key=lambda r: r['val_selection_loss']) if rows else None
    checkpoint = _checkpoint_info(run_dir/'checkpoints/best_roi.pth')
    if best is not None and checkpoint['present']:
        # on ties keep the first epoch, as the trainer does (strict <)
        checkpoint['matches_logged_best'] = checkpoint['epoch'] == best['epoch'] and math.isclose(
            checkpoint['selection_loss'], best['val_selection_loss'], rel_tol=1e-8, abs_tol=1e-12)
    else:
        checkpoint['matches_logged_best'] = None
    marker_epochs = _number(marker.get('epochs')) if marker else None
    complete = bool(marker and planned is not None and marker_epochs == planned and
                    not missing and not excess and not rejected and len(rows) == planned and
                    checkpoint['matches_logged_best'] is True)
    status = 'complete' if complete else 'inconsistent_completion' if marker else 'partial' if rows else 'not_started'
    warnings = []
    if marker and not complete:
        warnings.append('Completion marker, configured epochs, valid CSV rows or best checkpoint do not agree.')
    if rejected:
        warnings.append('Malformed/incomplete rows were excluded; they do not count as completed epochs.')
    if checkpoint['present'] and checkpoint['matches_logged_best'] is False:
        warnings.append('Best checkpoint differs from the log snapshot; during training checkpoint writes can precede CSV append.')
    if rows and not checkpoint['present']:
        warnings.append('Best checkpoint is absent; the best logged epoch can still be inspected.')

    def total(key):
        values = [r.get(key) for r in rows]
        return sum(values) if values and all(v is not None for v in values) else None

    result = dict(run_dir=str(run_dir), generated_at=datetime.now(timezone.utc).isoformat(),
        status=status, completed_epochs=len(rows), planned_epochs=planned,
        last_logged_epoch=epochs[-1] if epochs else None, missing_epochs=missing,
        unexpected_epochs=excess, rejected_rows=rejected, warnings=warnings,
        best_checkpoint=checkpoint, completion_marker=marker,
        best=_epoch_summary(best) if best else None,
        final_logged=_epoch_summary(rows[-1]) if rows else None,
        first_logged=_epoch_summary(rows[0]) if rows else None,
        final_vs_best_selection_change_percent=_change_percent(rows[-1]['val_selection_loss'], best['val_selection_loss']) if rows else None,
        optimization=dict(optimizer_updates=total('train_optimizer_updates'),
            amp_skipped_updates=total('train_amp_skipped_updates'),
            total_logged_epoch_seconds=total('epoch_seconds'),
            mean_epoch_seconds=float(np.mean([r['epoch_seconds'] for r in rows])) if rows and all(r.get('epoch_seconds') is not None for r in rows) else None),
        protocol=dict(task='additional_noise_reconstruction', target='noisy_original_observation',
            clean_ground_truth_available=False, metrics_domain='global signed-asinh normalized samples',
            physical_layer_contrast_measured=False,
            checkpoint_selection='mean of nonempty shallow/middle/deep ROI SmoothL1',
            validation='fixed depth and horizontal patch anchors with fixed added noise; overlapping patch pixels may repeat',
            identity='return the additionally corrupted input unchanged',
            improvement_sign='positive reduction percent is lower error against noisy reference, not proven removal of native noise',
            train_alpha=[args.get('alpha_min'), args.get('alpha_max')], val_alpha=1.,
            noise_scale=args.get('noise_scale'),
            train_val_comparison='Train uses changing crops and random alpha; validation uses fixed crops and alpha=1. The gap is not an exact like-for-like comparison.'),
        limited_pilot=bool(args.get('train_track_limit') or args.get('val_track_limit')))
    return result, rows


def _series(rows, key):
    return np.array([r.get(key) if r.get(key) is not None else np.nan for r in rows], dtype=float)


def plot_curves(rows, summary, path):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 12,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(2, 2, figsize=(15.5, 10.3))
    epochs = np.array([r['epoch'] for r in rows])
    colors = dict(train='#138a72', val='#d97732', shallow='#3274a1', middle='#8a64b0', deep='#c85255')
    ax = axs[0, 0]
    for key, label, color, style in [
            ('train_weighted_loss', 'Train weighted', colors['train'], '-'),
            ('val_weighted_loss', 'Validation weighted', colors['val'], '-'),
            ('train_selection_loss', 'Train depth-balanced', colors['train'], '--'),
            ('val_selection_loss', 'Validation depth-balanced (selection)', colors['val'], '--')]:
        ax.plot(epochs, _series(rows, key), label=label, color=color, linestyle=style, marker='.' if len(rows)<8 else None, linewidth=1.8)
    ax.set(title='Reconstruction losses', ylabel='SmoothL1 in normalized domain')
    ax.legend(fontsize=8.5)
    ax = axs[0, 1]
    for group in ('shallow', 'middle', 'deep'):
        ax.plot(epochs, _series(rows, f'val_{group}_loss'), color=colors[group], label=group.title(), linewidth=1.8, marker='.' if len(rows)<8 else None)
        ax.plot(epochs, _series(rows, f'val_{group}_identity_loss'), color=colors[group], linestyle=':', label=group.title()+' identity', linewidth=1.5, marker='x' if len(rows)<8 else None, markersize=4)
    ax.set(title='Validation by relative ROI depth', ylabel='SmoothL1 against noisy reference')
    ax.legend(fontsize=8.5, ncol=2)
    ax = axs[1, 0]
    for key, label, color, style in [
            ('val_roi_mae', 'ROI MAE', '#3274a1', '-'),
            ('val_roi_identity_mae', 'ROI identity MAE', '#3274a1', ':'),
            ('val_vertical_gradient_mae', 'Vertical-gradient MAE', '#8a64b0', '-'),
            ('val_vertical_gradient_identity_mae', 'Gradient identity MAE', '#8a64b0', ':')]:
        ax.plot(epochs, _series(rows, key), label=label, color=color, linestyle=style, linewidth=1.8, marker='.' if len(rows)<8 else None)
    ax.set(title='ROI and layer-difference diagnostics', ylabel='MAE in normalized domain')
    ax.legend(fontsize=8.5)
    ax = axs[1, 1]
    ax.bar(epochs, _series(rows, 'epoch_seconds'), width=.75, color='#d7e1e8', label='Epoch duration')
    ax.set(title='Optimization and runtime', ylabel='Seconds per epoch')
    secondary = ax.twinx()
    secondary.spines['right'].set_visible(True)
    secondary.plot(epochs, _series(rows, 'train_optimizer_updates'), color='#138a72', linewidth=1.5, marker='.' if len(rows)<8 else None, label='Optimizer updates')
    secondary.plot(epochs, _series(rows, 'train_amp_skipped_updates'), color='#c85255', linewidth=1.5, marker='x', markersize=4, label='AMP skipped updates')
    secondary.set_ylabel('Steps per epoch')
    secondary.yaxis.set_major_locator(MaxNLocator(integer=True))
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = secondary.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, fontsize=8.5, loc='upper left')
    for index, axis in enumerate(axs.flat):
        axis.set_xlabel('Completed epoch')
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
        axis.grid(axis='y', alpha=.18)
        if len(rows) == 1:
            axis.set_xlim(epochs[0]-.5, epochs[0]+.5)
            axis.set_xticks(epochs)
        if index < 3 and summary['best'] is not None:
            axis.axvline(summary['best']['epoch'], color='#455a64', linestyle='--', linewidth=.8, alpha=.5)
        if not rows:
            axis.text(.5, .5, 'No completed valid epochs', ha='center', va='center', transform=axis.transAxes)
    planned = summary['planned_epochs'] if summary['planned_epochs'] is not None else '?'
    best_note = f" | best logged epoch: {summary['best']['epoch']}" if summary['best'] else ''
    fig.suptitle('ROI training: loss and structure diagnostics', fontsize=18, fontweight='semibold', y=.98)
    fig.text(.5, .94, f"{summary['status'].upper()} | {summary['completed_epochs']} / {planned} epochs{best_note}", ha='center', fontsize=11, color='#455a64')
    fig.text(.05, .035, 'Noisy-reference reconstruction after additional measured noise. Lower error is not clean-ground-truth accuracy.\n'
             'Depth = relative ROI thirds. Gradient error is diagnostic only. Train/validation noise and sampling differ.', fontsize=9, color='#53636b', linespacing=1.6)
    fig.subplots_adjust(top=.88, bottom=.14, left=.07, right=.93, hspace=.34, wspace=.32)
    fig.savefig(path, dpi=160, facecolor='white')
    plt.close(fig)


def analyze_run(run_dir, out_dir):
    out_dir = Path(out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    summary, rows = summarize_run(run_dir)
    plot_curves(rows, summary, out_dir/'loss_curves.png')
    summary['curve_image'] = str(out_dir/'loss_curves.png')
    atomic_json(out_dir/'curve_summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run_dir', type=Path, default=ROOT/'runs/roi_v1_baseline')
    parser.add_argument('--out_dir', type=Path, default=ROOT/'outputs/roi_v1_analysis')
    args = parser.parse_args(argv)
    summary = analyze_run(args.run_dir, args.out_dir)
    print(json.dumps({key: summary[key] for key in ('status', 'completed_epochs', 'planned_epochs', 'best_checkpoint', 'curve_image')}, indent=2))


if __name__ == '__main__':
    main()
