"""Crop the same reflection region from the six saved arrays and plot them (no new inference)."""

from pathlib import Path
import json, zipfile
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, patches
from PIL import Image

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'outputs/whole_rgram_six_english_20261006/S_02304001'
OUT = SOURCE / 'reflection_roi'
OUT.mkdir(exist_ok=True)
meta = json.loads((SOURCE / 'metadata.json').read_text(encoding='utf-8'))
with np.load(ROOT / 'runs/sharad_v2_20260924_160/dataset/S_02304001_dataset.npz', allow_pickle=False) as z:
    surface = z['surface']
    s = surface[surface >= 0]
y0 = max(0, int(np.floor((s.min() - 100) / 100) * 100))
y1 = min(meta['shape'][0], int(np.ceil((s.max() + 180) / 100) * 100))
x0, x1 = 0, meta['shape'][1]
keys = [
    'original',
    'noisy_input',
    'recovered_from_noisy',
    'denoised_original',
    'removed_from_noisy',
    'removed_from_original',
]
with np.load(SOURCE / 'six_panel_arrays.npz', allow_pickle=False) as z:
    original = z['original']
    arrays = [z[k][y0:y1, x0:x1].copy() for k in keys]
    valid = z['valid_mask'][y0:y1, x0:x1]
    for i, k in enumerate(keys):
        np.testing.assert_array_equal(arrays[i], z[k][y0:y1, x0:x1])
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
c = meta['shared_image_scale']
norm = colors.SymLogNorm(linthresh=c['image_linthresh'], vmin=c['image_vmin'], vmax=c['image_vmax'])
limit = meta['shared_residual_limit']
dn = colors.SymLogNorm(linthresh=limit / 20, vmin=-limit, vmax=limit)
titles = [
    '1. Original radargram',
    '2. Radargram with added noise',
    '3. Recovered from noisy input',
    '4. Model applied to original',
    '5. Noise removed from noisy input',
    '6. Noise removed from original',
]
subs = [
    'O (noisy observation)',
    'Y = O + N_added',
    'D(Y)',
    'D(O) - independent inference',
    'Y - D(Y)',
    'O - D(O)',
]


def draw(ax, i):
    cmap = plt.get_cmap('gray' if i < 4 else 'RdBu_r').copy()
    cmap.set_bad('#bdbdbd')
    im = ax.imshow(
        np.ma.masked_invalid(arrays[i]),
        cmap=cmap,
        norm=norm if i < 4 else dn,
        extent=(x0, x1, y1, y0),
        aspect='equal',
        interpolation='nearest',
        rasterized=True,
    )
    ax.set_title(titles[i] + '\n' + subs[i], fontsize=12, pad=10)
    ax.set_xlabel('Along-track column')
    ax.set_ylabel('Original range-bin index')
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_yticks(np.arange(y0, y1 + 1, 300))
    return im


for i, k in enumerate(keys):
    fig, ax = plt.subplots(figsize=(13, 4.8), layout='constrained')
    im = draw(ax, i)
    fig.suptitle(f'S_02304001 | Reflection ROI: rows {y0}-{y1-1}, full width', fontsize=13)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label='Amplitude' if i < 4 else 'Amplitude difference')
    fig.savefig(OUT / f'{i+1:02d}_{k}_roi.png', dpi=230)
    plt.close(fig)
    cm = plt.get_cmap('gray' if i < 4 else 'RdBu_r')
    rgba = cm((norm if i < 4 else dn)(arrays[i]), bytes=True)
    rgba[~valid] = [189, 189, 189, 255]
    Image.fromarray(rgba[:, :, :3]).save(OUT / f'{i+1:02d}_{k}_roi_pixels.png')
    print('Saved ROI', i + 1, flush=True)
fig, axes = plt.subplots(2, 3, figsize=(24, 10))
fig.subplots_adjust(left=0.045, right=0.94, top=0.81, bottom=0.22, wspace=0.29, hspace=0.55)
for i, ax in enumerate(axes.flat):
    im = draw(ax, i)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.018, shrink=0.86)
    cb.ax.tick_params(labelsize=8)
    cb.set_label('Amplitude' if i < 4 else 'Amplitude difference', fontsize=9)
fig.suptitle('Reflection-region comparison', fontsize=24, y=0.975)
fig.text(
    0.5,
    0.916,
    f'S_02304001 | Same ROI in all six panels: columns {x0}-{x1-1}, rows {y0}-{y1-1}',
    ha='center',
    fontsize=13,
)
fig.text(
    0.5,
    0.872,
    'Original coordinates retained; no surface flattening | Existing full-frame inference, cropped for display only',
    ha='center',
    fontsize=11,
)
fig.text(
    0.045,
    0.121,
    'Panel order: original / noisy input / recovered input / denoised original / removed from noisy input / removed from original.',
    fontsize=11,
)
fig.text(
    0.045,
    0.081,
    'Color limits are unchanged from the full-frame comparison: one shared scale for panels 1-4 and one shared scale for panels 5-6.',
    fontsize=11,
)
fig.text(
    0.045,
    0.041,
    'Actual model outputs. The original is not a clean target; removed components may contain useful signal.',
    fontsize=11,
)
fig.savefig(OUT / 'six_panel_reflection_roi_en.png', dpi=210, bbox_inches='tight', pad_inches=0.16)
fig.savefig(OUT / 'six_panel_reflection_roi_en.svg', bbox_inches='tight', pad_inches=0.16)
plt.close(fig)
fig, ax = plt.subplots(figsize=(10, 8.6), layout='constrained')
im = ax.imshow(
    np.ma.masked_invalid(original),
    cmap='gray',
    norm=norm,
    extent=(0, original.shape[1], original.shape[0], 0),
    interpolation='nearest',
    aspect='equal',
)
ax.add_patch(
    patches.Rectangle((x0 + 2, y0), x1 - x0 - 4, y1 - y0, fill=False, edgecolor='#ffad32', linewidth=2.2)
)
ax.text(
    100,
    y0 - 90,
    f'Selected reflection ROI: rows {y0}-{y1-1}',
    color='#ffad32',
    fontsize=11,
    bbox=dict(facecolor='black', alpha=0.6, edgecolor='none', pad=4),
)
ax.set_title('ROI location on the original full-frame radargram\nS_02304001', fontsize=14)
ax.set_xlabel('Along-track column')
ax.set_ylabel('Original range-bin index')
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label='Amplitude')
fig.savefig(OUT / 'roi_location_en.png', dpi=200)
plt.close(fig)
np.savez_compressed(
    OUT / 'roi_arrays.npz', **dict(zip(keys, arrays)), valid_mask=valid, x_start=x0, y_start=y0
)
info = dict(
    source_arrays=str((SOURCE / 'six_panel_arrays.npz').resolve()),
    columns=[x0, x1],
    rows=[y0, y1],
    bounds='end exclusive',
    selection='Full along-track width; detected surface envelope plus 100 rows above and 180 below, rounded outward to hundreds',
    surface_min=int(s.min()),
    surface_max=int(s.max()),
    spatial_transform='rectangle crop only, no flattening',
    new_inference=False,
    panel_order=keys,
    shared_scales_unchanged=True,
    all_text_english=True,
    exact_source_slices_verified=True,
)
(OUT / 'metadata.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
with zipfile.ZipFile(
    SOURCE.parent / 'S_02304001_reflection_roi_english.zip', 'w', zipfile.ZIP_DEFLATED
) as archive:
    for p in OUT.iterdir():
        if p.is_file() and p.suffix != '.npz':
            archive.write(p, arcname=p.name)
    archive.write(Path(__file__), arcname=Path(__file__).name)
print(json.dumps(info), flush=True)
