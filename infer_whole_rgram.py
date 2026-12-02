"""Run a checkpoint trained on the reflection band over a whole radargram (experimental)."""

from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from dataset import normalize_log1p_percentile
from infer_full_image import load_model, get_window_starts, denormalize_log1p
from data_process import read_rgram_img_from_lbl, subtract_bottom_noise_mean
from experiment_utils import atomic_json, sha256_file


@torch.no_grad()
def infer_tiled_2d(
    raw,
    model,
    device,
    p1,
    p99,
    offset=0.0,
    patch_h=176,
    patch_w=256,
    overlap_h=88,
    overlap_w=128,
    batch_size=8,
    amp=True,
    progress=None,
):
    raw = np.asarray(raw, np.float32)
    if raw.ndim != 2 or min(raw.shape) < 1 or batch_size < 1:
        raise ValueError('Invalid image or batch size')
    if not np.isfinite(offset):
        raise ValueError('Invalid offset')
    ys = get_window_starts(raw.shape[0], patch_h, overlap_h)
    xs = get_window_starts(raw.shape[1], patch_w, overlap_w)
    valid = np.isfinite(raw)
    if not valid.any():
        raise ValueError('No valid input pixels')
    x = normalize_log1p_percentile(np.where(valid, raw - offset, 0.0), p1, p99)
    x[~valid] = 0
    accum = np.zeros_like(raw)
    weights = np.zeros_like(raw)
    # tapered window weights, kept above zero so the image border is still covered
    wy = np.maximum(np.hanning(patch_h), 0.05)
    wx = np.maximum(np.hanning(patch_w), 0.05)
    window = (wy[:, None] * wx[None, :]).astype(np.float32)
    coords = [(y, z) for y in ys for z in xs]
    model.eval()
    for start in range(0, len(coords), batch_size):
        batch_coords = coords[start : start + batch_size]
        tiles = np.zeros((len(batch_coords), 1, patch_h, patch_w), np.float32)
        shapes = []
        for i, (y, z) in enumerate(batch_coords):
            tile = x[y : y + patch_h, z : z + patch_w]
            h, w = tile.shape
            tiles[i, 0, :h, :w] = tile
            shapes.append((h, w))
        tensor = torch.from_numpy(tiles).to(device)
        with torch.amp.autocast(device_type=device.type, enabled=amp and device.type == 'cuda'):
            prediction = model(tensor)
        if prediction.shape != tensor.shape:
            raise ValueError('Unexpected model output shape')
        prediction = prediction.float().cpu().numpy()[:, 0]
        if not np.isfinite(prediction).all():
            raise FloatingPointError('Non-finite prediction')
        for pred, (y, z), (h, w) in zip(prediction, batch_coords, shapes):
            accum[y : y + h, z : z + w] += pred[:h, :w] * window[:h, :w]
            weights[y : y + h, z : z + w] += window[:h, :w]
        if progress and (start // batch_size % 10 == 0 or start + batch_size >= len(coords)):
            progress(min(start + batch_size, len(coords)), len(coords))
    if not (weights > 0).all():
        raise RuntimeError('Uncovered pixels')
    predicted = accum / weights
    output_norm = x - predicted
    reconstructed_input = denormalize_log1p(x, p1, p99) + offset
    direct = denormalize_log1p(output_norm, p1, p99) + offset
    # second variant: add back what the clipping in the transform threw away
    correction = reconstructed_input - direct
    preserved = raw - correction
    for a in (predicted, output_norm, direct, preserved, correction):
        a[~valid] = np.nan
    return dict(
        original=raw,
        denoised_preserve_input=preserved,
        denoised_direct_inverse=direct,
        removed_preserve_input=correction,
        predicted_noise_norm=predicted,
        denoised_norm=output_norm,
        valid_mask=valid,
        weight_sum=weights,
        normalization_loss=raw - reconstructed_input,
        tile_count=len(coords),
    )


def render(result, out, track):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import colors, font_manager
    from PIL import Image

    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    raw = result['original']
    valid = result['valid_mask']
    h, w = raw.shape
    low, high = np.percentile(raw[valid], [1, 99.7])
    threshold = max(float(np.median(np.abs(raw[valid]))), 1e-9)
    norm = colors.SymLogNorm(linthresh=threshold, vmin=low, vmax=high)
    diff = result['removed_preserve_input']
    limit = max(float(np.percentile(np.abs(diff[valid]), 99.5)), 1e-9)
    dn = colors.SymLogNorm(linthresh=max(limit / 20, 1e-10), vmin=-limit, vmax=limit)
    arrays = [raw, result['denoised_preserve_input'], result['denoised_direct_inverse'], diff]
    titles = [
        '① 原始雷达图',
        '② 整图降噪：补回归一化丢失的输入差额',
        '③ 整图降噪：沿用原流程直接逆变换',
        '④ 整图去除分量：① − ②',
    ]
    names = ['01_original', '02_full_denoised_preserve', '03_full_denoised_direct', '04_removed_preserve']

    def draw(ax, i):
        cm = plt.get_cmap('gray' if i < 3 else 'RdBu_r').copy()
        cm.set_bad('#bdbdbd')
        im = ax.imshow(
            np.ma.masked_invalid(arrays[i]),
            cmap=cm,
            norm=norm if i < 3 else dn,
            aspect='equal',
            extent=(0, w, h, 0),
            interpolation='nearest',
            rasterized=True,
        )
        ax.set_title(titles[i], fontsize=12, pad=10)
        ax.set_xlabel('沿轨列索引')
        ax.set_ylabel('原始距离向行索引')
        return im

    for i, name in enumerate(names):
        fig, ax = plt.subplots(figsize=(10, 8.4), layout='constrained')
        im = draw(ax, i)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label='原始幅值' if i < 3 else '原始幅值差')
        fig.suptitle(f'{track} | 完整 {w} × {h} | 全部有效像素参与推理', fontsize=12)
        fig.savefig(out / (name + '.png'), dpi=190)
        plt.close(fig)
        cm = plt.get_cmap('gray' if i < 3 else 'RdBu_r')
        rgba = cm((norm if i < 3 else dn)(arrays[i]), bytes=True)
        rgba[~valid] = [189, 189, 189, 255]
        Image.fromarray(rgba[:, :, :3]).save(out / (name + '_pixels.png'))
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.subplots_adjust(left=0.055, right=0.95, bottom=0.10, top=0.88, wspace=0.24, hspace=0.26)
    for i, ax in enumerate(axes.flat):
        im = draw(ax, i)
        fig.colorbar(im, ax=ax, fraction=0.027, pad=0.02)
    fig.suptitle('现有 checkpoint 的整图推理试验', fontsize=23, y=0.965)
    fig.text(
        0.5, 0.921, f'{track} | 全幅 {w} × {h}，不拉平、不按地表裁剪 | 二维重叠滑窗', ha='center', fontsize=12
    )
    fig.text(
        0.055,
        0.057,
        '①②③共用色标。②与③使用同一次网络预测，区别只在数值还原；④为有正负的实际改变量。',
        fontsize=11,
    )
    fig.text(
        0.055,
        0.027,
        '此模型仅在地表下短区域训练：整图推理已覆盖全部像素，但不能据此认定整图去噪有效或弱层无损。',
        fontsize=11,
    )
    fig.savefig(out / 'whole_rgram_comparison.png', dpi=180)
    plt.close(fig)
    return dict(
        image_vmin=float(low), image_vmax=float(high), image_linthresh=threshold, residual_limit=limit
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rgram_lbl', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--overlap_h', type=int, default=88)
    p.add_argument('--overlap_w', type=int, default=128)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--no_amp', action='store_true')
    p.add_argument('--bottom_ratio', type=float, default=0.1)
    a = p.parse_args()
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'result.npz').exists() or (out / 'status.json').exists():
        raise FileExistsError('Use a fresh output directory')
    tick = time.monotonic()
    atomic_json(out / 'status.json', dict(state='running', stage='loading'))
    try:
        torch.set_num_threads(4)
        device = torch.device(a.device)
        model, args = load_model(Path(a.checkpoint), device)
        bounds = args.get('_normalization')
        if not bounds:
            raise ValueError('Checkpoint must include normalization')
        raw, _ = read_rgram_img_from_lbl(a.rgram_lbl)
        raw = np.asarray(raw, np.float32)
        _, offset, _ = subtract_bottom_noise_mean(raw, a.bottom_ratio)

        def progress(done, total):
            print(f'tiles {done}/{total}, elapsed {time.monotonic()-tick:.1f}s', flush=True)
            atomic_json(
                out / 'status.json',
                dict(state='running', stage='inference', tiles_done=done, tiles_total=total),
            )

        result = infer_tiled_2d(
            raw,
            model,
            device,
            bounds['p1'],
            bounds['p99'],
            offset,
            args.get('patch_h', 176),
            args.get('patch_w', 256),
            a.overlap_h,
            a.overlap_w,
            a.batch_size,
            not a.no_amp,
            progress,
        )
        valid = result['valid_mask']
        processed = int(valid.sum())

        def stats(mask):
            v = mask & valid
            original = raw[v].astype(np.float64)
            den = result['denoised_preserve_input'][v].astype(np.float64)
            return dict(
                pixels=int(v.sum()),
                original_std=float(original.std()),
                denoised_std=float(den.std()),
                removed_rms=float(np.sqrt(np.mean((original - den) ** 2))),
                changed_fraction=float(np.mean(original != den)),
            )

        finite_raw = raw[valid]
        clip_in = raw - offset
        meta = dict(
            track=Path(a.rgram_lbl).stem,
            shape=list(raw.shape),
            checkpoint=str(Path(a.checkpoint).resolve()),
            checkpoint_sha256=sha256_file(a.checkpoint),
            rgram_lbl=str(Path(a.rgram_lbl).resolve()),
            rgram_lbl_sha256=sha256_file(a.rgram_lbl),
            background_offset=offset,
            normalization=bounds,
            patch=[args['patch_h'], args['patch_w']],
            overlap=[a.overlap_h, a.overlap_w],
            tiles=result['tile_count'],
            processed_valid_pixels=processed,
            total_pixels=int(raw.size),
            coverage_valid_fraction=1.0,
            input_below_zero_fraction=float(np.mean(clip_in[valid] < 0)),
            input_high_clipped_fraction=float(
                np.mean(np.log1p(np.maximum(clip_in[valid], 0)) > bounds['p99'])
            ),
            whole=stats(valid),
            rendering=None,
            warning='Band-trained checkpoint; full-image efficacy not validated.',
            preserve_formula='O - [inverse(T(O-offset)) - inverse(D(T(O-offset)))]',
            direct_formula='inverse(D(T(O-offset))) + offset',
        )
        band = np.zeros_like(valid)
        band[: raw.shape[0] // 2] = True
        meta['upper_half'] = stats(band)
        band[:] = False
        band[int(raw.shape[0] * 0.9) :] = True
        meta['bottom_ten_percent'] = stats(band)
        atomic_json(out / 'status.json', dict(state='running', stage='rendering'))
        meta['rendering'] = render(result, out, meta['track'])
        np.savez_compressed(
            out / 'result.npz',
            **{k: v for k, v in result.items() if k not in ('denoised_norm',)},
            background_offset=offset,
        )
        atomic_json(out / 'metadata.json', meta)
        atomic_json(
            out / 'status.json',
            dict(state='complete', elapsed_seconds=time.monotonic() - tick, processed_valid_pixels=processed),
        )
        print(json.dumps(meta, ensure_ascii=False), flush=True)
    except BaseException as exc:
        atomic_json(out / 'status.json', dict(state='failed', error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
