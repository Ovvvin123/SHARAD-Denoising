"""Three-panel example for the README: original, denoised, and what was removed.

  python docs/figures/make_example_figure.py --npz outputs/<run>/S_00598101_icebody-1.npz --out docs/figures/example_S_00598101.png

The NPZ is one written by `roi_training.infer_n2n run`. Every panel is drawn at one image
pixel per radar sample.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

EPS = 1e-7          # at or below this a sample is zero fill


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--npz', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--title', default='')
    args = parser.parse_args()

    with np.load(args.npz) as data:
        raw, den = data['input_raw'].astype(np.float64), data['denoised_power'].astype(np.float64)
        roi, box = data['roi_mask'], data['bbox_xyxy_exclusive']
    seen = np.isfinite(raw) & (raw > EPS)
    done = seen & np.isfinite(den) & (den > 0)
    raw_db = np.where(seen, 10 * np.log10(np.where(seen, raw, 1)), np.nan)
    den_db = np.where(done, 10 * np.log10(np.where(done, den, 1)), np.nan)
    low, high = np.percentile(raw_db[roi & seen], [1, 99.5])
    removed = raw_db - den_db

    h, w = raw.shape
    left, gap, bar, top, bottom = 80, 24, 14, 70, 56
    width = left + 3 * w + 2 * gap + 2 * (bar + 70)
    height = top + h + bottom
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    extent = (box[0], box[2], box[3], box[1])

    def panel(x, image, title, **kw):
        ax = fig.add_axes([x / width, bottom / height, w / width, h / height])
        cmap = plt.get_cmap(kw.pop('cmap')).copy()
        cmap.set_bad('#b0b0b0')
        im = ax.imshow(np.ma.masked_invalid(image), cmap=cmap, aspect='auto', interpolation='nearest',
                       extent=extent, **kw)
        ax.set_title(title, fontsize=9, loc='left')
        ax.tick_params(labelsize=7)
        ax.set_xlabel('column', fontsize=8)
        return ax, im

    x1 = left
    x2 = x1 + w + gap
    x3 = x2 + w + bar + 70 + gap
    ax, im = panel(x1, raw_db, 'Original', cmap='gray', vmin=low, vmax=high)
    ax.set_ylabel('row', fontsize=8, rotation=0, labelpad=14)
    ax2, _ = panel(x2, den_db, 'Denoised', cmap='gray', vmin=low, vmax=high)
    ax2.set_yticklabels([])
    ax3, dm = panel(x3, removed, 'Removed: original / denoised', cmap='RdBu_r', vmin=-6, vmax=6)
    ax3.set_yticklabels([])
    for x, mappable in ((x2 + w + 8, im), (x3 + w + 8, dm)):
        cax = fig.add_axes([x / width, bottom / height, bar / width, h / height])
        fig.colorbar(mappable, cax=cax).set_label('dB', fontsize=8)
        cax.tick_params(labelsize=7)
    head = f'{args.title}   ' if args.title else ''
    fig.text(left / width, 1 - 22 / height,
             f'{head}10·log10(P), display range {low:.1f} to {high:.1f} dB; difference panel ±6 dB',
             fontsize=9, va='center')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=100)
    print(args.out, f'{width}x{height}', f'range {low:.1f}..{high:.1f} dB')


if __name__ == '__main__':
    main()
