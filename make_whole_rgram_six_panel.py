"""Six-panel figure from a whole-radargram inference result."""

from pathlib import Path
import argparse, json, zipfile
import numpy as np
import torch
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from PIL import Image
from infer_whole_rgram import infer_tiled_2d
from infer_full_image import load_model
from experiment_utils import atomic_json, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source_dir', default='outputs/whole_rgram_trial_20261005/S_02304001')
    parser.add_argument('--out_dir', default='outputs/whole_rgram_six_english_20261006/S_02304001')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--noise_factor', type=float, default=5.0)
    a = parser.parse_args()
    source = Path(a.source_dir)
    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(a.noise_factor) or a.noise_factor < 0:
        raise ValueError('Invalid noise factor')
    meta = json.loads((source / 'metadata.json').read_text(encoding='utf-8'))
    assert sha256_file(meta['checkpoint']) == meta['checkpoint_sha256']
    with np.load(source / 'result.npz', allow_pickle=False) as z:
        original = z['original']
        denoised_original = z['denoised_preserve_input']
        valid = z['valid_mask']
        offset = float(z['background_offset'])
    h, w = original.shape
    # fixed-seed noise for the whole frame
    # drawn per column from the centred bottom-band values
    pool = original[int(0.9 * h) :, :] - offset
    if not np.isfinite(pool).all():
        raise ValueError('Noise reference contains invalid samples')
    rng = np.random.default_rng(a.seed)
    sample_rows = rng.integers(0, pool.shape[0], size=(h, w), dtype=np.int32)
    added = (a.noise_factor * pool[sample_rows, np.arange(w)[None, :]]).astype(np.float32)
    del sample_rows
    noisy = original + added
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    model, args = load_model(Path(meta['checkpoint']), device)
    norm = args['_normalization']

    def progress(done, total):
        print(f'Noisy-input inference: {done}/{total} tiles', flush=True)
        atomic_json(out / 'status.json', dict(state='running', stage='inference', done=done, total=total))

    result = infer_tiled_2d(
        noisy,
        model,
        device,
        norm['p1'],
        norm['p99'],
        offset,
        *meta['patch'],
        *meta['overlap'],
        8,
        True,
        progress,
    )
    recovered = result['denoised_preserve_input']
    removed_noisy = noisy - recovered
    removed_original = original - denoised_original
    assert result['valid_mask'].shape == valid.shape and np.array_equal(result['valid_mask'], valid)
    assert np.all(result['weight_sum'] > 0)
    np.testing.assert_allclose(noisy[valid], (original + added)[valid], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose((recovered + removed_noisy)[valid], noisy[valid], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(
        (denoised_original + removed_original)[valid], original[valid], rtol=1e-5, atol=1e-7
    )
    del result, model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    arrays = [original, noisy, recovered, denoised_original, removed_noisy, removed_original]
    names = [
        '01_original',
        '02_noisy_input',
        '03_recovered_from_noisy',
        '04_denoised_original',
        '05_noise_removed_from_noisy',
        '06_noise_removed_from_original',
    ]
    titles = [
        '1. Original radargram',
        '2. Radargram with added noise',
        '3. Recovered from noisy input',
        '4. Model applied to original',
        '5. Noise removed from noisy input',
        '6. Noise removed from original',
    ]
    subtitles = [
        'O (noisy observation)',
        'Y = O + N_added',
        'D(Y)',
        'D(O) - independent inference',
        'Y - D(Y)',
        'O - D(O)',
    ]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.unicode_minus': True})
    old = meta['rendering']
    image_norm = colors.SymLogNorm(
        linthresh=old['image_linthresh'], vmin=old['image_vmin'], vmax=old['image_vmax']
    )
    limit = max(
        float(
            np.percentile(
                np.concatenate([np.abs(removed_noisy[valid]), np.abs(removed_original[valid])]), 99.5
            )
        ),
        1e-9,
    )
    residual_norm = colors.SymLogNorm(linthresh=limit / 20, vmin=-limit, vmax=limit)

    def draw(ax, i):
        cmap = plt.get_cmap('gray' if i < 4 else 'RdBu_r').copy()
        cmap.set_bad('#bdbdbd')
        im = ax.imshow(
            np.ma.masked_invalid(arrays[i]),
            cmap=cmap,
            norm=image_norm if i < 4 else residual_norm,
            aspect='equal',
            extent=(0, w, h, 0),
            interpolation='nearest',
            rasterized=True,
        )
        ax.set_title(titles[i] + '\n' + subtitles[i], fontsize=11, pad=10)
        ax.set_xlabel('Along-track column')
        ax.set_ylabel('Original range-bin index')
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        return im

    atomic_json(out / 'status.json', dict(state='running', stage='rendering'))
    for i, name in enumerate(names):
        fig, ax = plt.subplots(figsize=(10, 8.4), layout='constrained')
        im = draw(ax, i)
        fig.suptitle(f'S_02304001 | Full frame: {w} x {h}', fontsize=13)
        fig.colorbar(
            im, ax=ax, fraction=0.03, pad=0.02, label='Amplitude' if i < 4 else 'Amplitude difference'
        )
        fig.savefig(out / (name + '.png'), dpi=220)
        plt.close(fig)
        cm = plt.get_cmap('gray' if i < 4 else 'RdBu_r')
        rgba = cm((image_norm if i < 4 else residual_norm)(arrays[i]), bytes=True)
        rgba[~valid] = [189, 189, 189, 255]
        Image.fromarray(rgba[:, :, :3]).save(out / (name + '_pixels.png'))
        del rgba
        print('Saved', name, flush=True)
    fig, axes = plt.subplots(2, 3, figsize=(22, 15.5))
    fig.subplots_adjust(left=0.044, right=0.945, bottom=0.14, top=0.87, wspace=0.26, hspace=0.28)
    for i, ax in enumerate(axes.flat):
        im = draw(ax, i)
        cb = fig.colorbar(im, ax=ax, fraction=0.027, pad=0.02)
        cb.ax.tick_params(labelsize=8)
        cb.set_label('Amplitude' if i < 4 else 'Amplitude difference', fontsize=9)
    fig.suptitle('Full-frame radar denoising: six-panel comparison', fontsize=23, y=0.971)
    fig.text(
        0.5,
        0.93,
        f'S_02304001 | {w} x {h} | Original coordinates, no spatial cropping | Checkpoint: epoch 160',
        ha='center',
        fontsize=12,
    )
    fig.text(
        0.044,
        0.099,
        f'Added noise: bottom-region empirical samples, independently resampled per column; scale = {a.noise_factor:g}, seed = {a.seed}.',
        fontsize=11,
    )
    fig.text(
        0.044,
        0.073,
        'Panels 1-4 share one amplitude scale; panels 5-6 share one symmetric difference scale. Both use nonlinear display scales.',
        fontsize=11,
    )
    fig.text(
        0.044,
        0.047,
        'D(Y) and D(O) are independent full-frame model applications with the same input-preserving reconstruction. No direct-inverse panel.',
        fontsize=11,
    )
    fig.text(
        0.044,
        0.021,
        'Actual inference outputs, not idealized images. Removed components may include signal; full-frame efficacy is not yet validated.',
        fontsize=11,
    )
    fig.savefig(out / 'six_panel_comparison_en.png', dpi=200, bbox_inches='tight', pad_inches=0.15)
    fig.savefig(out / 'six_panel_comparison_en.svg', bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)
    atomic_json(out / 'status.json', dict(state='running', stage='saving_data'))
    np.savez_compressed(
        out / 'six_panel_arrays.npz',
        original=original,
        noisy_input=noisy,
        recovered_from_noisy=recovered,
        denoised_original=denoised_original,
        removed_from_noisy=removed_noisy,
        removed_from_original=removed_original,
        added_noise=added,
        valid_mask=valid,
    )
    info = dict(
        source_result=str((source / 'result.npz').resolve()),
        source_result_sha256=sha256_file(source / 'result.npz'),
        checkpoint=meta['checkpoint'],
        checkpoint_sha256=meta['checkpoint_sha256'],
        shape=[h, w],
        panel_order=names,
        original_denoising='Reused unchanged from existing input-preserving full-frame result',
        noisy_denoising='Fresh full-frame inference, same checkpoint, original background offset, normalization, patch and overlap',
        added_noise=dict(
            method='Empirical bottom 10% samples centered by original background mean, iid draws within each column',
            seed=a.seed,
            scale=a.noise_factor,
            scope='All valid pixels of the full image',
            spatial_correlation_preserved=False,
            note='New demonstration corruption, not the earlier band-only evaluation protocol; no clean ground truth.',
        ),
        reconstruction='input-preserving for both passes',
        background_offset=offset,
        normalization=norm,
        shared_image_scale=old,
        shared_residual_limit=limit,
        noise_input_negative_fraction=float(np.mean(noisy[valid] < 0)),
        coverage_valid_fraction=1.0,
        arithmetic_checks_passed=True,
        all_figure_text_english=True,
    )
    atomic_json(out / 'metadata.json', info)
    readme = '''Six-panel full-frame comparison (actual model inference)

Reading order is left-to-right, then top-to-bottom:
1. Original radargram O (already contains measurement noise).
2. Noisy input Y = O + added noise.
3. Recovered noisy input D(Y).
4. Independently denoised original D(O), reused exactly from the earlier input-preserving output.
5. Removed component Y - D(Y).
6. Removed component O - D(O).

The old direct-inverse panel is excluded. Every panel covers the full original image.
The additional corruption is a reproducible new realization: bottom 10% empirical values minus the original background mean, resampled independently within each column, multiplied by 5. It preserves the per-column empirical distribution but not spatial correlations. It is an illustrative test, not the old formal test benchmark. Synthetic input values are not clipped on disk; display limits can saturate negative or very bright values.
Both inference passes use the same normalization and the same original background offset. The noisy pass uses the same patch size, overlap, tapered blending and input-preserving reconstruction as the original pass.
Panels 1-4 use a shared amplitude scale; panels 5-6 use a shared symmetric scale. Color scaling does not alter saved arrays.
Removed components may contain useful signal. There is no clean ground truth for the original radargram.

Files: labeled individual PNGs, original-dimension *_pixels.png, combined PNG/SVG, numerical NPZ and metadata. The image ZIP excludes the large NPZ, which remains in this folder.
'''
    (out / 'README.txt').write_text(readme, encoding='utf-8')
    with zipfile.ZipFile(out.parent / 'S_02304001_six_panel_english.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.png', '.svg', '.txt', '.json') and f.name != 'status.json':
                z.write(f, arcname=f.name)
        z.write(Path(__file__), arcname=Path(__file__).name)
    atomic_json(
        out / 'status.json', dict(state='complete', panels=6, shape=[h, w], arithmetic_checks_passed=True)
    )
    print(json.dumps(dict(output=str(out.resolve()), state='complete', panels=6)), flush=True)


if __name__ == '__main__':
    main()
