"""Structure-guided enhancement around a denoiser.

Idea of the structure enhancement denoising of Fang and Zhang (Remote Sensing 2022; 2025, 17, 3783):
a denoiser also removes weak layers, so after every denoising pass the layer crests are located in the
denoised image, those samples are brightened a little in the INPUT, and the input is denoised again.
Their denoiser is PID; here it is the Noisier2Noise network, used as it is. Nothing is trained.

  crest      a local maximum along depth (per column) of the denoised image in dB whose prominence
             is at least ``prominence`` dB (their script: islocalmax(..., 1, 'MinProminence', 1))
  boost      dB + strength * |dB| at the crests (their script multiplies negative dB values by 0.98);
             with strength 0.02 that is about +0.8 dB at -40 dB

This is an enhancement for display, not a denoising result. It adds gain where a crest was found, so
layer strengths change and a crest that is really noise gets stronger too. Its output is saved apart
from the denoised power.

  python -m roi_training.enhance_sed accept --checkpoint runs/n2n_log_a1_e40/checkpoints/best_n2n.pth --out_dir outputs/<new>
  python -m roi_training.enhance_sed run --checkpoint runs/n2n_log_a1_e40/checkpoints/best_n2n.pth \
      --tracks S_00598101 S_00523601 --out_dir outputs/<new>

Only validation tracks are used.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

STRENGTH, PROMINENCE, ROUNDS = 0.02, 1.0, 2          # the values of the published script
EPS = 1e-7                                           # at or below this a sample is zero fill


def decibel(power):
    with np.errstate(divide='ignore', invalid='ignore'):
        return 10 * np.log10(power)


def crests(db, prominence=PROMINENCE):
    """Local maxima along depth, column by column, that stand out by at least ``prominence`` dB.

    Samples that are not finite never count and are treated as very low, so a crest beside a gap is
    judged by its other side. Every column is judged on its own.
    """
    db = np.asarray(db, dtype=np.float64)
    finite = np.isfinite(db)
    if not finite.any():
        return np.zeros(db.shape, bool)
    filled = np.where(finite, db, db[finite].min() - 1e3)
    found = np.zeros(db.shape, bool)
    for column in range(db.shape[1]):
        rows, _ = find_peaks(filled[:, column], prominence=prominence)
        found[rows, column] = True
    return found & finite


def enhance(denoise, power, rounds=ROUNDS, strength=STRENGTH, prominence=PROMINENCE, usable=None):
    """Denoise, then ``rounds`` times: brighten the input at the crests of the last result and denoise again.

    ``denoise`` maps a power image to a power image and must give the same answer for the same input
    (the same added speckle every time). Returns the enhanced image and a record with the plain
    denoising result of the first pass, how often each sample was brightened and the brightened input.
    """
    power = np.asarray(power, dtype=np.float64)
    with np.errstate(invalid='ignore'):
        ok = np.isfinite(power) & (power > EPS)
    if usable is not None:
        ok &= np.asarray(usable, bool)
    working = power.copy()
    output = np.asarray(denoise(working), dtype=np.float64)
    first, count = output, np.zeros(power.shape, np.int16)
    for _ in range(rounds):
        with np.errstate(invalid='ignore'):
            solved = np.isfinite(output) & (output > 0)
        found = crests(np.where(solved, decibel(np.where(solved, output, 1.)), np.nan), prominence) & ok
        level = decibel(np.where(ok, working, 1.))
        working = np.where(found, 10 ** ((level + strength * np.abs(level)) / 10), working)
        count += found
        output = np.asarray(denoise(working), dtype=np.float64)
    return output, dict(denoised=first, boosts=count, boosted_input=working)


def block_enhancer(base, rounds=ROUNDS, strength=STRENGTH, prominence=PROMINENCE):
    """A ``fn(stack, seed)`` for roi_training.acceptance around another block denoiser ``base``.

    Every image of the stack gets its own crests. The seed is passed on unchanged, so every round
    and every variant of a block sees the same added speckle.
    """
    def enhanced(stack, seed=0):
        stack = np.asarray(stack, dtype=np.float64)
        working = stack.copy()
        output = np.asarray(base(working.copy(), seed), dtype=np.float64)
        for _ in range(rounds):
            for index in range(len(stack)):
                solved = np.isfinite(output[index]) & (output[index] > 0)
                found = crests(np.where(solved, decibel(np.where(solved, output[index], 1.)), np.nan), prominence)
                level = decibel(working[index])
                working[index] = np.where(found, 10 ** ((level + strength * np.abs(level)) / 10), working[index])
            output = np.asarray(base(working.copy(), seed), dtype=np.float64)
        return output
    return enhanced


def crest_statistics(base, blocks, seeds, prominence=PROMINENCE):
    """Share of samples that count as a crest in the plain denoising result of each block."""
    shares = []
    for block, seed in zip(blocks, seeds):
        output = np.asarray(base(np.asarray(block, dtype=np.float64)[None], int(seed)), dtype=np.float64)[0]
        shares.append(float(crests(decibel(np.where(output > 0, output, np.nan)), prominence).mean()))
    return shares


# ---------------------------------------------------------------- figure

def enhancement_figure(path, raw, denoised, enhanced, observed, roi, heading, origin=(0, 0), change_span=3.):
    """Original, denoised, enhanced and what the enhancement changed: one image pixel per radar sample.

    The first three panels share one dB range taken from the original inside the ROI (1st to 99.5th
    percentile). The fourth is 10*log10(enhanced / denoised): 0 where the enhancement changed nothing.
    """
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from roi_training.acceptance import INK, INK_MUTED, INK_SECONDARY, SURFACE

    with np.errstate(invalid='ignore', divide='ignore'):
        seen = np.asarray(observed, bool) & np.isfinite(raw) & (raw > EPS)
        solved = seen & np.isfinite(denoised) & (denoised > 0) & np.isfinite(enhanced) & (enhanced > 0)
        before = np.ma.masked_where(~seen, 10 * np.log10(np.where(seen, raw, 1.)))
        after = np.ma.masked_where(~solved, 10 * np.log10(np.where(solved, denoised, 1.)))
        raised = np.ma.masked_where(~solved, 10 * np.log10(np.where(solved, enhanced, 1.)))
    change = np.ma.masked_where(~solved, raised.filled(0.) - after.filled(0.))
    reference = before[np.asarray(roi, bool) & seen].compressed()
    if not len(reference):
        raise ValueError('The ROI has no observed sample to set the display range')
    low, high = (float(v) for v in np.percentile(reference, [1, 99.5]))
    high = max(high, low + 1e-6)
    rows, columns = raw.shape
    left, top, gap, bottom, dpi, panels = 170, 96, 62, 86, 100, 4
    right = max(250, 1500 - left - columns)
    width, height = left + columns + right, top + panels * rows + (panels - 1) * gap + bottom
    fonts = {'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
             'axes.unicode_minus': False}
    grey = plt.get_cmap('gray').copy()
    grey.set_bad('#d43f8d')
    diverging = LinearSegmentedColormap.from_list('changed', ['#1d5fb4', '#f4f4f1', '#c8501e'])
    diverging.set_bad('#d43f8d')
    x0, y0 = origin
    with plt.rc_context(fonts):
        fig = plt.figure(figsize=((width + 0.01) / dpi, (height + 0.01) / dpi), dpi=dpi, facecolor=SURFACE)

        def panel(index, title, rgba, scale):
            y = bottom + (panels - 1 - index) * (rows + gap)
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
        panel(2, f'增强图（不是去噪结果，层的亮度被人为加强）：同一显示范围 {low:.1f} 到 {high:.1f} dB',
              scale.to_rgba(raised), scale)
        scale = ScalarMappable(Normalize(-change_span, change_span), diverging)
        ax = panel(3, f'增强改了什么：10·log10(增强图 ÷ 去噪图)，显示范围 ±{change_span:g} dB。'
                      '0 表示没变，正数（橙）是被提亮，负数（蓝）是被压暗', scale.to_rgba(change), scale)
        ax.set_xlabel('沿轨方向的列（整幅雷达图里的坐标）', fontsize=9, color=INK_SECONDARY)
        fig.text(left / width, 1 - 30 / height, heading, ha='left', va='center', fontsize=12, fontweight='bold', color=INK)
        fig.text(left / width, 18 / height,
                 '洋红色是没有观测或没有估计的格子。增强图只用于显示：被认成层的地方亮度被加强，不能用来比较层的强弱；'
                 '被认错的噪声也会被加强。没有干净真值。', ha='left', va='center', fontsize=8, color=INK_MUTED)
        fig.savefig(path, dpi=dpi, facecolor=SURFACE)
        plt.close(fig)
    return dict(low_db=low, high_db=high, change_span_db=float(change_span), image_size=[int(width), int(height)])


# ---------------------------------------------------------------- command line

def _settings(args):
    return dict(rounds=args.rounds, strength=args.strength, prominence_db=args.prominence,
                crest='local maximum along depth per column with at least this prominence in dB',
                boost='dB + strength * |dB| at the crests of the last result, applied to the input, then denoised again',
                after='Fang and Zhang, structure enhancement denoising; their denoiser PID is replaced by the network')


def accept(args):
    """Measure the plain denoiser and its enhanced versions on the fixed acceptance blocks."""
    from roi_training import acceptance as acc
    from roi_training.infer_n2n import block_denoiser

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    document = json.loads(Path(args.samples).read_text(encoding='utf-8'))
    samples = document['samples']
    blocks = acc.load_blocks(document, args.manifest)
    base, info = block_denoiser(args.checkpoint, exclude_tracks={s['track_id'] for s in samples}, passes=args.passes,
                                device=args.device)
    methods = {'identity': acc.identity, 'boxcar9': acc.boxcar9, 'n2n': base}
    acc.METHOD_LABELS['n2n'] = f"N2N α={info['alpha']:g}（第 {info['checkpoint_epoch']} 轮，K={args.passes}）"
    variants = {}
    for prominence in args.prominence:
        name = f'n2n_sed_p{prominence:g}'
        methods[name] = block_enhancer(base, args.rounds, args.strength, prominence)
        acc.METHOD_LABELS[name] = f'N2N 加“找峰、加强”（突出度 {prominence:g} dB，{args.rounds} 轮）'
        variants[name] = dict(rounds=args.rounds, strength=args.strength, prominence_db=prominence)
    records, summaries = acc.run_acceptance(methods, samples, blocks)
    noise = [(block, sample['seed']) for block, sample in zip(blocks, samples) if sample['class'] == 'pure_noise']
    false_crests = {f'{prominence:g}': float(np.mean(crest_statistics(base, [b for b, _ in noise], [s for _, s in noise],
                                                                      prominence))) for prominence in args.prominence}
    gates = {name: dict(gate2=acc.gate2(summaries, name), gate3_fidelity=acc.gate3_fidelity(summaries, name))
             for name in ['n2n'] + list(variants)}
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(schema='radar_sed_on_n2n_trial_v1', created_at=datetime.now(timezone.utc).isoformat(),
                   purpose='trial: structure-guided enhancement around the Noisier2Noise denoiser; display only',
                   samples=str(args.samples), samples_sha256=acc._file_sha256(args.samples), model=info,
                   variants=variants, crest_share_in_pure_noise_blocks=false_crests, summaries=summaries, gates=gates,
                   clean_ground_truth=False, enhanced_output_is_not_denoised_data=True)
    (out_dir / 'summary.json').write_text(json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False) + '\n',
                                          encoding='utf-8', newline='\n')
    (out_dir / 'per_block.json').write_text(json.dumps(records, ensure_ascii=False, allow_nan=False) + '\n',
                                            encoding='utf-8', newline='\n')
    (out_dir / 'comparison.md').write_text(
        acc.markdown_report('试验：在 N2N 外面套“找峰、加强”（增强显示，不是去噪结果）', summaries) + '\n',
        encoding='utf-8', newline='\n')
    print(json.dumps(dict(out_dir=str(out_dir), methods=list(methods), crest_share_in_pure_noise=false_crests,
                          gate2={name: [g['gate2']['failed'], g['gate2']['borderline']] for name, g in gates.items()},
                          fidelity={name: g['gate3_fidelity']['failed'] for name, g in gates.items()}), ensure_ascii=True))


def run(args):
    """Enhanced display images of whole ROI crops of validation tracks, saved apart from the denoised power."""
    import torch
    from experiment_utils import atomic_json
    from roi_training import infer_n2n
    from roi_training.dataset_n2n import SpeckleFields
    from roi_training.prepare import load_manifest

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    prominence = args.prominence[0]
    model, checkpoint = infer_n2n.load_model(args.checkpoint, args.device)
    device = next(model.parameters()).device
    info = infer_n2n._checkpoint_info(args.checkpoint, checkpoint, args.passes)
    alpha, offset, settings = float(info['alpha']), float(info['log_mean_c']), checkpoint['args']
    manifest = load_manifest(settings['manifest'], verify_files=False)
    by_track = {}
    for record in manifest['records']:
        by_track.setdefault(record['track_id'], []).append(record)
    for track in args.tracks:
        if track not in by_track or by_track[track][0]['split'] != 'val':
            raise ValueError(f'Only validation tracks of the training manifest are processed here: {track}')
    fields = SpeckleFields(settings['speckle_fields'], settings['speckle_table'], settings['manifest'],
                           {track: rows[0] for track, rows in by_track.items()})
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for track in args.tracks:
        field, blocked = fields.field(fields.noise_track(track)), fields.blocked_columns(track)
        for record in by_track[track]:
            with np.load(record['npz_path'], allow_pickle=False) as z:
                raw = np.asarray(z['input_raw'], np.float32)
                valid, roi = np.asarray(z['valid_mask'], bool), np.asarray(z['roi_mask'], bool)
                bbox = np.asarray(z['bbox_xyxy_exclusive'], np.int64)
            seed = infer_n2n._record_seed(args.seed, record['id'])
            with np.errstate(invalid='ignore'):
                observed = valid & np.isfinite(raw) & (raw > EPS)

            def denoise(power):
                with torch.no_grad():
                    result = infer_n2n.denoise_crop(np.where(observed, power, raw).astype(np.float32), valid, field, model,
                                                    device, alpha, offset, args.passes, seed,
                                                    (settings['patch_h'], settings['patch_w']))
                return result['denoised']

            enhanced, extra = enhance(denoise, raw, args.rounds, args.strength, prominence, usable=observed)
            denoised = extra['denoised']
            judged = roi & observed & ~blocked[int(bbox[0]):int(bbox[2])][None, :]
            stem = record['id'].replace('/', '_')
            np.savez_compressed(out_dir / f'{stem}.npz', input_raw=raw, denoised_power=denoised.astype(np.float32),
                                enhanced_display=enhanced.astype(np.float32), boosts=extra['boosts'], observed=observed,
                                roi_mask=roi, bbox_xyxy_exclusive=bbox)
            display = enhancement_figure(
                out_dir / f'{stem}.png', raw, denoised, enhanced, observed, judged,
                f"{record['id']}（验证集）：N2N 第 {info['checkpoint_epoch']} 轮（K={args.passes}）外面套“找峰、加强”，"
                f"突出度 {prominence:g} dB，{args.rounds} 轮", origin=(int(bbox[0]), int(bbox[1])))
            with np.errstate(invalid='ignore', divide='ignore'):
                both = judged & np.isfinite(denoised) & (denoised > 0) & np.isfinite(enhanced) & (enhanced > 0)
                change = 10 * np.log10(enhanced[both] / denoised[both])
            reports.append(dict(record_id=record['id'], track_id=track, crop_shape=list(raw.shape), seed=seed, display=display,
                                crest_share_in_roi=float((extra['boosts'][judged] > 0).mean()),
                                mean_ratio_enhanced_over_denoised=float(enhanced[both].mean() / denoised[both].mean()),
                                change_db_mean=float(change.mean()), change_db_p99=float(np.percentile(change, 99))))
            print(f"enhance_sed: {record['id']}, crests on {reports[-1]['crest_share_in_roi']:.1%} of the ROI samples, "
                  f"mean brightness x{reports[-1]['mean_ratio_enhanced_over_denoised']:.3f}", flush=True)
    summary = dict(schema='radar_sed_on_n2n_display_v1', created_at=datetime.now(timezone.utc).isoformat(), model=info,
                   settings=_settings(argparse.Namespace(rounds=args.rounds, strength=args.strength, prominence=prominence)),
                   seed=args.seed, clean_ground_truth=False, enhanced_output_is_not_denoised_data=True, gain_applied=True,
                   display='10*log10(P) in dB, one image pixel per radar sample', records=reports)
    atomic_json(out_dir / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('accept', 'run'):
        sub = commands.add_parser(name)
        sub.add_argument('--checkpoint', required=True)
        sub.add_argument('--out_dir', required=True)
        sub.add_argument('--passes', type=int, default=8)
        sub.add_argument('--rounds', type=int, default=ROUNDS)
        sub.add_argument('--strength', type=float, default=STRENGTH)
        sub.add_argument('--prominence', type=float, action='append', help='dB; may be repeated for accept')
        sub.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    commands.choices['accept'].add_argument('--manifest', default='runs/roi_icebody_v1_data/manifest.json')
    commands.choices['accept'].add_argument('--samples', default='splits/acceptance_samples_v2.json')
    commands.choices['run'].add_argument('--tracks', nargs='+', required=True)
    commands.choices['run'].add_argument('--seed', type=int, default=20261116)
    args = parser.parse_args(argv)
    args.prominence = args.prominence or [PROMINENCE]
    if args.rounds < 1 or args.strength <= 0 or min(args.prominence) <= 0:
        parser.error('rounds, strength and prominence must be positive')
    (accept if args.command == 'accept' else run)(args)


if __name__ == '__main__':
    main()
