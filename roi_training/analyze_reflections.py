"""Compare layer structure before and after denoising an ROI.

Windows and peak / valley positions are picked on the noisy input before the model
output is looked at. This shows whether layers are preserved; it is not an accuracy
against clean data.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import torch

from experiment_utils import atomic_json, sha256_file
from model_unet import ResidualUNet
from roi_training.dataset import depth_bins
from roi_training.infer import predict_normalized
from roi_training.prepare import load_manifest, normalize

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACKS = (
    (
        'S_00195201',
        'retained_reference',
        'Retained pilot example; broad reflection band with a short candidate gap.',
    ),
    (
        'S_00253101',
        'retained_variable_reference',
        'Retained pilot example; larger top-boundary variation than the first reference.',
    ),
    (
        'S_00598101',
        'thick_deep_band',
        'Largest median annotated thickness among validation records (source geometry only).',
    ),
    (
        'S_00523601',
        'low_top_variation',
        'Lowest top-boundary range among validation records wider than 600 samples.',
    ),
    (
        'S_01636801',
        'strong_boundary_variation',
        'Largest top-boundary range among validation records; a challenging variable-geometry case.',
    ),
    (
        'S_04424201',
        'large_bridged_gap',
        'Largest automatically bridged candidate gap in validation; stresses uncertain support.',
    ),
)


def verify_inference_sources(contract):
    """Check that the model, transform, tiling and depth-bin code are the ones used in this run."""
    for relative in (
        'model_unet.py',
        'roi_training/prepare.py',
        'roi_training/infer.py',
        'roi_training/dataset.py',
    ):
        if contract.get('source_sha256', {}).get(relative) != sha256_file(ROOT / relative):
            raise ValueError(f'Frozen comparison dependency changed: {relative}')


def read_record(record):
    with np.load(record['npz_path'], allow_pickle=False) as z:
        return {
            k: z[k]
            for k in (
                'input_raw',
                'valid_mask',
                'roi_mask',
                'bridge_mask',
                'bbox_xyxy_exclusive',
                'region_x_range_exclusive',
                'top_row_original',
                'bottom_row_original',
            )
        }


def source_profile(raw, valid, x0, x1, y0, y1):
    """Mean over columns at the original sample rows (no vertical alignment)."""
    values, mask = raw[y0:y1, x0:x1], valid[y0:y1, x0:x1] & np.isfinite(raw[y0:y1, x0:x1])
    counts = mask.sum(axis=1)
    result = np.divide(
        np.where(mask, values, 0.0).sum(axis=1, dtype=np.float64),
        counts,
        out=np.full(y1 - y0, np.nan),
        where=counts > 0,
    )
    return result


def choose_source_peaks(profile, original_y0, max_peaks=8):
    """Pick peak / valley positions on the input; smoothing is only used to locate them."""
    profile = np.asarray(profile, dtype=float)
    if len(profile) < 20 or not np.isfinite(profile).all():
        return []
    smooth = gaussian_filter1d(profile, 1.2)
    difference = np.diff(profile)
    jitter = np.median(np.abs(difference - np.median(difference))) / 0.67448975 / np.sqrt(2)
    span = float(np.percentile(smooth, 95) - np.percentile(smooth, 5))
    floor = max(float(np.max(np.abs(profile))) * 1e-12, np.finfo(float).tiny)
    prominence = max(2.5 * float(jitter), 0.03 * span, floor)
    peaks, properties = find_peaks(smooth, distance=7, prominence=prominence)
    candidates = [
        (int(p), float(pr)) for p, pr in zip(peaks, properties['prominences']) if 10 <= p < len(profile) - 10
    ]
    # one peak from each depth third if possible, then the strongest of the rest
    picked = []
    for band in range(3):
        group = [(p, pr) for p, pr in candidates if min(2, int(3 * p / len(profile))) == band]
        picked.extend(sorted(group, key=lambda x: x[1], reverse=True)[:2])
    for candidate in sorted(candidates, key=lambda x: x[1], reverse=True):
        if len(picked) >= max_peaks:
            break
        if candidate not in picked:
            picked.append(candidate)
    rows = []
    for p, pr in sorted(picked[:max_peaks]):
        # valleys are fixed on the input as well
        left = max(1, p - 14) + int(np.argmin(smooth[max(1, p - 14) : p - 2]))
        right = p + 3 + int(np.argmin(smooth[p + 3 : min(len(profile) - 1, p + 15)]))
        rows.append(
            dict(
                peak_row=int(original_y0 + p),
                left_valley_row=int(original_y0 + left),
                right_valley_row=int(original_y0 + right),
                source_prominence=pr,
                measurement_half_width=1,
                local_peak_search_radius=3,
            )
        )
    return rows


def _runs(mask):
    padded = np.r_[False, mask, False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2], edges[1::2]))


def choose_windows(data):
    raw, roi, bridge = data['input_raw'], data['roi_mask'], data['bridge_mask']
    bx, by, ex, ey = map(int, data['bbox_xyxy_exclusive'])
    rx0, rx1 = map(int, data['region_x_range_exclusive'])
    tops, bottoms = data['top_row_original'], data['bottom_row_original']
    supported = np.any(roi & ~bridge, axis=0)
    runs = _runs(supported)
    if not runs:
        raise ValueError('No originally detected support available for a profile window')
    a, b = max(runs, key=lambda pair: pair[1] - pair[0])
    width = min(24, b - a)
    best = None
    for x0 in np.unique(np.round(np.linspace(a, b - width, min(40, b - a - width + 1))).astype(int)):
        first, last = bx + x0 - rx0, bx + x0 + width - rx0
        top, bottom = tops[first:last], bottoms[first:last]
        # prefer windows with little bending and long vertical support (geometry only)
        common = int(bottom.min() - top.max())
        score = common - 5 * float(np.ptp(top))
        if best is None or score > best[0]:
            best = (score, x0, int(top.max()), int(bottom.min()))
    _, px0, py0, py1 = best
    if py1 - py0 < 20:
        raise ValueError('Profile has insufficient shared vertical support')
    centre = px0 + width // 2
    zw = min(320, b - a)
    zx0 = min(max(centre - zw // 2, a), b - zw)
    col0, col1 = bx + zx0 - rx0, bx + zx0 + zw - rx0
    ztop, zbottom = tops[col0:col1], bottoms[col0:col1]
    zy0 = int(np.floor(np.median(ztop + 0.60 * (zbottom - ztop))))
    zy1 = min(ey, int(np.ceil(zbottom.max())) + 8)
    profile_bbox = list(map(int, [bx + px0, py0, bx + px0 + width, py1]))
    deep_bbox = list(map(int, [bx + zx0, max(by, zy0), bx + zx0 + zw, zy1]))
    profile = source_profile(raw, data['valid_mask'], px0, px0 + width, py0 - by, py1 - by)
    return profile_bbox, deep_bbox, choose_source_peaks(profile, py0)


def select_examples(manifest_path, out_dir):
    manifest_path, out_dir = Path(manifest_path).resolve(), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / 'comparison_selection.json'
    if target.exists():
        raise FileExistsError('Selection is frozen already; use a new directory for a new selection')
    manifest = load_manifest(manifest_path, verify_files=True)
    entries = []
    fig, axes = plt.subplots(3, 2, figsize=(15, 12), layout='constrained')
    for (track, category, rationale), ax in zip(DEFAULT_TRACKS, axes.flat):
        records = [r for r in manifest['records'] if r['split'] == 'val' and r['track_id'] == track]
        if len(records) != 1:
            raise ValueError(f'Expected one fixed validation record for {track}')
        r = records[0]
        data = read_record(r)
        profile_bbox, deep_bbox, peaks = choose_windows(data)
        annotation = json.loads(Path(r['annotation_path']).read_text(encoding='utf-8'))
        connection = (annotation.get('detector') or {}).get('connection', {})
        entries.append(
            dict(
                track_id=track,
                record_id=r['id'],
                split='val',
                category=category,
                rationale=rationale,
                npz_path=r['npz_path'],
                source_npz_fingerprint=r['fingerprints']['npz'],
                bbox_xyxy_exclusive=data['bbox_xyxy_exclusive'].tolist(),
                region_x_range_exclusive=data['region_x_range_exclusive'].tolist(),
                top_row_original=data['top_row_original'].tolist(),
                bottom_row_original=data['bottom_row_original'].tolist(),
                observed_support_intervals=connection.get('observed_support_intervals', []),
                bridged_gap_intervals=connection.get('gap_intervals', []),
                profile_bbox_xyxy_exclusive=profile_bbox,
                deep_zoom_bbox_xyxy_exclusive=deep_bbox,
                fixed_source_peaks=peaks,
            )
        )
        shown = normalize(np.where(data['valid_mask'], data['input_raw'], 0), manifest['normalization'])
        lo, hi = np.percentile(shown[data['roi_mask']], [1, 99.5])
        bx, by, ex, ey = map(int, data['bbox_xyxy_exclusive'])
        ax.imshow(shown, cmap='gray', vmin=lo, vmax=hi, aspect='auto', extent=[bx, ex, ey, by])
        from matplotlib.patches import Rectangle

        for box, color in ((deep_bbox, '#13c5dd'), (profile_bbox, '#e6b552')):
            x0, y0, x1, y1 = box
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color=color, lw=1.3))
        ax.set_title(f'{track} | {category}', fontsize=10)
        ax.set_xlabel('Original column')
        ax.set_ylabel('Original sample row')
    fig.suptitle('Source-only selection: cyan = fixed deep zoom; gold = fixed profile window', fontsize=14)
    fig.savefig(out_dir / 'source_selection.png', dpi=150)
    plt.close(fig)
    selection = dict(
        schema='ice_reflection_comparison_selection_v1',
        created_at=datetime.now(timezone.utc).isoformat(),
        manifest_path=str(manifest_path),
        manifest_sha256=sha256_file(manifest_path),
        normalization=manifest['normalization'],
        selection_basis='source_geometry_and_fixed_pilot_references_only',
        selected_without_formal_trained_outputs=True,
        split='val',
        entries=entries,
        conventions=dict(
            box='original [x0,y0,x1,y1], exclusive end',
            depth='sample rows / annotated-band fraction, not metres',
            profile='mean over the fixed columns without flattening',
            peaks='source-only candidate maxima, not confirmed physical interfaces',
            peak_selection_smoothing='sigma1.2 rows only to choose locations; measurements use unsmoothed raw profiles',
        ),
    )
    atomic_json(target, selection)
    return selection


def _average_at(profile, row, y0, half=1):
    i = int(row - y0)
    if i - half < 0 or i + half >= len(profile):
        return None
    values = profile[i - half : i + half + 1]
    return float(np.mean(values)) if np.isfinite(values).all() else None


def profile_diagnostics(original, denoised, y0, peaks):
    result = []
    for location in peaks:
        half = location.get('measurement_half_width', 1)

        def values(profile):
            peak = _average_at(profile, location['peak_row'], y0, half)
            left = _average_at(profile, location['left_valley_row'], y0, half)
            right = _average_at(profile, location['right_valley_row'], y0, half)
            contrast = peak - (left + right) / 2 if None not in (peak, left, right) else None
            return peak, contrast

        sp, sc = values(original)
        dp, dc = values(denoised)
        radius = location.get('local_peak_search_radius', 3)
        pos = int(location['peak_row'] - y0)
        a, b = max(0, pos - radius), min(len(denoised), pos + radius + 1)
        smooth = gaussian_filter1d(denoised, 1.2)
        shift = int(a + np.argmax(smooth[a:b]) - pos) if np.isfinite(smooth[a:b]).all() else None
        result.append(
            dict(
                **location,
                source_peak_mean=sp,
                denoised_peak_mean=dp,
                source_peak_valley_contrast=sc,
                denoised_peak_valley_contrast=dc,
                contrast_retention_ratio=dc / sc if sc is not None and sc > 0 and dc is not None else None,
                local_maximum_shift_rows=shift,
            )
        )
    pairs = []
    for first, second in zip(result[:-1], result[1:]):
        a, b = first['source_peak_valley_contrast'], second['source_peak_valley_contrast']
        c, d = first['denoised_peak_valley_contrast'], second['denoised_peak_valley_contrast']
        source_ratio = a / b if a is not None and b is not None and min(a, b) > 0 else None
        output_ratio = c / d if c is not None and d is not None and min(c, d) > 0 else None
        pairs.append(
            dict(
                first_peak_row=first['peak_row'],
                second_peak_row=second['peak_row'],
                source_contrast_ratio=source_ratio,
                denoised_contrast_ratio=output_ratio,
                relative_ratio_retention=(
                    output_ratio / source_ratio if source_ratio and output_ratio is not None else None
                ),
            )
        )
    return dict(
        peaks=result,
        adjacent_peak_contrast_ratios=pairs,
        peaks_are_source_candidates=True,
        metrics_are_preservation_changes_not_accuracy=True,
        relative_amplitudes_are_noisy_reference_proxies=True,
        stable_peak_locations_do_not_prove_signal_preservation=True,
    )


def region_diagnostics(raw, den, roi, bridge, bins):
    result = {}
    masks = {
        'roi': roi,
        'detected': roi & ~bridge,
        'bridge': roi & bridge,
        **{name: roi & (bins == i) for i, name in enumerate(('shallow', 'middle', 'deep'))},
    }
    for name, mask in masks.items():
        source_mask = mask & np.isfinite(raw)
        source_count = int(source_mask.sum())
        nonfinite_count = int((source_mask & ~np.isfinite(den)).sum())
        mask = source_mask & np.isfinite(den)
        count = int(mask.sum())
        nonnegative_source = int((source_mask & (raw >= 0)).sum())
        negative_source = int((source_mask & (raw < 0)).sum())
        negative_output = int((mask & (den < 0)).sum())
        newly_negative = int((mask & (raw >= 0) & (den < 0)).sum())
        integrity = dict(
            source_valid_pixels=source_count,
            output_nonfinite_pixels=nonfinite_count,
            output_nonfinite_fraction=nonfinite_count / source_count if source_count else None,
            source_negative_pixels=negative_source,
            source_negative_fraction=negative_source / source_count if source_count else None,
            output_negative_pixels=negative_output,
            output_negative_fraction_of_finite=negative_output / count if count else None,
            newly_negative_pixels=newly_negative,
            newly_negative_fraction_of_nonnegative_source=(
                newly_negative / nonnegative_source if nonnegative_source else None
            ),
        )
        if not count:
            result[name] = dict(pixels=0, **integrity)
            continue
        source, output = raw[mask].astype(float), den[mask].astype(float)
        delta = output - source
        scale = float(np.mean(np.abs(source)))
        source_rms = float(np.sqrt(np.mean(source**2)))
        removed_rms = float(np.sqrt(np.mean(delta**2)))
        result[name] = dict(
            pixels=count,
            **integrity,
            mean_absolute_source=scale,
            mean_absolute_change=float(np.mean(np.abs(delta))),
            mean_signed_change=float(np.mean(delta)),
            signed_change_over_absolute_source=float(np.mean(delta)) / scale if scale > 0 else None,
            source_rms=source_rms,
            removed_rms=removed_rms,
            removed_rms_over_source_rms=removed_rms / source_rms if source_rms > 0 else None,
            absolute_change_over_absolute_source=float(np.mean(np.abs(delta))) / scale if scale > 0 else None,
        )
    adjacent = (
        roi[1:]
        & roi[:-1]
        & np.isfinite(raw[1:])
        & np.isfinite(raw[:-1])
        & np.isfinite(den[1:])
        & np.isfinite(den[:-1])
    )
    source_gradient = np.diff(raw.astype(float), axis=0)
    delta_gradient = np.diff(den.astype(float), axis=0) - source_gradient
    ref = float(np.mean(np.abs(source_gradient[adjacent]))) if adjacent.any() else 0.0
    result['vertical_gradient'] = dict(
        pairs=int(adjacent.sum()),
        mean_absolute_change=float(np.mean(np.abs(delta_gradient[adjacent]))) if adjacent.any() else None,
        change_over_source_gradient=(
            float(np.mean(np.abs(delta_gradient[adjacent]))) / ref if ref > 0 else None
        ),
    )
    return result


def plot_comparison(folder, entry, data, den, norm, source_prof, output_prof, diagnostics):
    raw, valid, roi = data['input_raw'], data['valid_mask'], data['roi_mask']
    bx, by, ex, ey = map(int, data['bbox_xyxy_exclusive'])
    source = normalize(np.where(valid, raw, 0), norm)
    output = normalize(np.where(valid, den, 0), norm)
    lo, hi = np.percentile(source[roi], [1, 99.5])
    hi = max(float(hi), float(lo) + 1e-8)
    residual = raw.astype(float) - den.astype(float)
    rlim = max(float(np.percentile(np.abs(residual[roi]), 99.5)), np.finfo(float).tiny)
    source_rms = float(np.sqrt(np.mean(raw[roi].astype(float) ** 2)))
    removed_rms = float(np.sqrt(np.mean(residual[roi] ** 2)))
    rms_note = (
        f'Removed RMS / source RMS = {removed_rms/source_rms:.2%}' if source_rms > 0 else 'Source RMS is zero'
    )
    zx0, zy0, zx1, zy1 = entry['deep_zoom_bbox_xyxy_exclusive']
    zoom = np.s_[zy0 - by : zy1 - by, zx0 - bx : zx1 - bx]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), layout='constrained')
    for row, (sl, extent, label) in enumerate(
        (
            (np.s_[:, :], [bx, ex, ey, by], 'Full selected ROI'),
            (zoom, [zx0, zx1, zy1, zy0], 'Fixed deep zoom'),
        )
    ):
        for col, (array, title) in enumerate(
            ((source, 'Source observation'), (output, 'Denoised'), (residual, 'Removed: source − denoised'))
        ):
            ax = axes[row, col]
            if col < 2:
                im = ax.imshow(
                    np.ma.masked_where(~valid[sl], array[sl]),
                    cmap='gray',
                    vmin=lo,
                    vmax=hi,
                    aspect='auto',
                    extent=extent,
                )
            else:
                im = ax.imshow(
                    np.ma.masked_where(~valid[sl], array[sl]),
                    cmap='RdBu_r',
                    vmin=-rlim,
                    vmax=rlim,
                    aspect='auto',
                    extent=extent,
                )
                fig.colorbar(im, ax=ax, label=f'Raw power difference (±{rlim:.3g})', shrink=0.8)
            if row == 0:
                for a, b in entry['bridged_gap_intervals']:
                    ax.axvspan(a, b, color='#f2ae40', alpha=0.10)
            ax.set_title(f'{label}: {title}', fontsize=11)
            ax.set_xlabel('Original column')
            ax.set_ylabel('Original sample row')
    fig.suptitle(
        f"{entry['track_id']} — fixed source windows, no gain or flattening\n"
        f'Source/denoised share one signed-asinh display scale; residual has its own ±{rlim:.3g} raw scale.\n'
        f'{rms_note}; changes are not clean-signal accuracy. Amber = bridged columns.',
        fontsize=13,
    )
    fig.savefig(folder / 'comparison.png', dpi=160)
    plt.close(fig)
    px0, py0, px1, py1 = entry['profile_bbox_xyxy_exclusive']
    rows = np.arange(py0, py1)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, layout='constrained')
    axes[0].plot(rows, source_prof, label='Source noisy observation', color='#555555', lw=1.2)
    axes[0].plot(rows, output_prof, label='Denoised; same columns and raw scale', color='#087f8c', lw=1.2)
    axes[1].plot(rows, source_prof - output_prof, color='#ad4d47', lw=1, label='Removed component')
    for item in diagnostics['peaks']:
        p = item['peak_row']
        axes[0].axvline(p, color='#d6a545', lw=0.7, alpha=0.7)
        axes[0].scatter([p], [item['source_peak_mean']], s=16, color='#a57a20')
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(loc='upper right')
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3))
        ax.set_ylabel('Raw mean backscatter power')
    axes[1].axhline(0, color='black', lw=0.7)
    axes[1].set_xlabel('Original sample row (increases downward in the radargram)')
    fig.suptitle(
        f"{entry['track_id']} | fixed columns [{px0}, {px1}) — no alignment or intensity rescaling\n"
        'Gold marks = source-selected candidate peaks; location/contrast changes are diagnostics, not accuracy.',
        fontsize=12,
    )
    fig.savefig(folder / 'vertical_profile.png', dpi=160)
    plt.close(fig)


def run_analysis(checkpoint_path, selection_path, out_dir, device='cuda'):
    selection_path = Path(selection_path)
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get('pipeline') != 'roi_training_v1':
        raise ValueError('Expected ROI checkpoint')
    contract, args = checkpoint['contract'], checkpoint['args']
    if (
        selection['manifest_sha256'] != contract['manifest_sha256']
        or sha256_file(selection['manifest_path']) != selection['manifest_sha256']
    ):
        raise ValueError('Selection and checkpoint must refer to the same frozen manifest')
    manifest = load_manifest(selection['manifest_path'], verify_files=True)
    if (
        manifest['normalization'] != contract['normalization']
        or selection['normalization'] != manifest['normalization']
    ):
        raise ValueError('Normalization mismatch')
    verify_inference_sources(contract)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise FileExistsError('Use an empty comparison output directory')
    device = torch.device(device)
    torch.set_num_threads(4)
    model = ResidualUNet(
        in_channels=1,
        out_channels=1,
        **{k: args[k] for k in ('base_channels', 'depth', 'norm', 'up_mode', 'dropout')},
    ).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    reports = []
    for entry in selection['entries']:
        records = [r for r in manifest['records'] if r['id'] == entry['record_id']]
        if len(records) != 1 or records[0]['split'] != 'val' or records[0]['npz_path'] != entry['npz_path']:
            raise ValueError('Selection record differs from frozen validation input')
        record = records[0]
        data = read_record(record)
        result = predict_normalized(
            data['input_raw'],
            data['valid_mask'],
            model,
            device,
            manifest['normalization'],
            args['patch_h'],
            args['patch_w'],
            args['batch_size'],
            amp=not args['no_amp'],
        )
        den = result['denoised_raw']
        bx, by, ex, ey = map(int, data['bbox_xyxy_exclusive'])
        px0, py0, px1, py1 = entry['profile_bbox_xyxy_exclusive']
        source_prof = source_profile(
            data['input_raw'], data['valid_mask'], px0 - bx, px1 - bx, py0 - by, py1 - by
        )
        output_prof = source_profile(den, data['valid_mask'], px0 - bx, px1 - bx, py0 - by, py1 - by)
        profile_report = profile_diagnostics(source_prof, output_prof, py0, entry['fixed_source_peaks'])
        bins = depth_bins(
            data['roi_mask'],
            data['bbox_xyxy_exclusive'],
            data['region_x_range_exclusive'],
            data['top_row_original'],
            data['bottom_row_original'],
        )
        report = dict(
            track_id=entry['track_id'],
            record_id=entry['record_id'],
            category=entry['category'],
            original_roi=data['bbox_xyxy_exclusive'].tolist(),
            deep_zoom=entry['deep_zoom_bbox_xyxy_exclusive'],
            profile_bbox=entry['profile_bbox_xyxy_exclusive'],
            tile_count=result['tile_count'],
            raw_domain_changes=region_diagnostics(
                data['input_raw'], den, data['roi_mask'], data['bridge_mask'], bins
            ),
            profile_diagnostics=profile_report,
            clean_ground_truth=False,
            accuracy_measured=False,
            physical_layer_labels_available=False,
            brighter_is_not_a_success_criterion=True,
        )
        folder = out_dir / entry['track_id']
        folder.mkdir()
        np.savez_compressed(
            folder / 'result.npz',
            input_raw=data['input_raw'],
            denoised_raw=den,
            removed_raw=result['removed_raw'],
            valid_mask=data['valid_mask'],
            roi_mask=data['roi_mask'],
            bbox_xyxy_exclusive=data['bbox_xyxy_exclusive'],
            source_profile=source_prof,
            denoised_profile=output_prof,
            profile_rows_original=np.arange(py0, py1),
            profile_x_range_original=np.array([px0, px1]),
        )
        plot_comparison(
            folder, entry, data, den, manifest['normalization'], source_prof, output_prof, profile_report
        )
        atomic_json(folder / 'report.json', report)
        reports.append(report)
        print(
            f"Compared {entry['track_id']}: {len(profile_report['peaks'])} fixed source peaks; {result['tile_count']} tiles",
            flush=True,
        )
    summary = dict(
        schema='ice_reflection_preservation_comparison_v1',
        checkpoint_path=str(checkpoint_path.resolve()),
        checkpoint_sha256=sha256_file(checkpoint_path),
        checkpoint_epoch=checkpoint['epoch'],
        selection_path=str(selection_path.resolve()),
        selection_sha256=sha256_file(selection_path),
        analysis_script_sha256=sha256_file(__file__),
        inference_script_sha256=sha256_file(ROOT / 'roi_training/infer.py'),
        created_at=datetime.now(timezone.utc).isoformat(),
        reports=reports,
        clean_ground_truth=False,
        summary_scope='selected_validation_cases_only; raw-domain changes, not clean-signal accuracy',
    )
    atomic_json(out_dir / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('select')
    p.add_argument('--manifest', required=True)
    p.add_argument('--out_dir', required=True)
    p = sub.add_parser('run')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--selection', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    a = parser.parse_args(argv)
    if a.command == 'select':
        select_examples(a.manifest, a.out_dir)
    else:
        run_analysis(a.checkpoint, a.selection, a.out_dir, a.device)


if __name__ == '__main__':
    main()
