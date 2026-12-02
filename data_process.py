from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def parse_rgram_lbl(lbl_path):
    """Read a SHARAD RGRAM PDS3 .LBL file and return what is needed to read the IMG."""
    lbl_path = Path(lbl_path)
    text = lbl_path.read_text(errors="ignore")

    def get_int(key):
        m = re.search(rf"\b{key}\s*=\s*(\d+)", text, flags=re.IGNORECASE)
        if m is None:
            raise ValueError(f"LBL 中没有找到 {key}")
        return int(m.group(1))

    def get_str(key):
        m = re.search(rf"\b{key}\s*=\s*\"?([^\"\n\r]+)\"?", text, flags=re.IGNORECASE)
        if m is None:
            raise ValueError(f"LBL 中没有找到 {key}")
        return m.group(1).strip()

    m = re.search(r"\^IMAGE\s*=\s*\"?([^\"\n\r]+)\"?", text, flags=re.IGNORECASE)
    if m is None:
        raise ValueError("LBL 中没有找到 ^IMAGE")
    image_name = m.group(1).strip()

    lines = get_int("LINES")
    samples = get_int("LINE_SAMPLES")
    sample_type = get_str("SAMPLE_TYPE").upper()
    sample_bits = get_int("SAMPLE_BITS")

    return {
        "image_name": image_name,
        "lines": lines,
        "samples": samples,
        "sample_type": sample_type,
        "sample_bits": sample_bits,
    }


def read_rgram_img_from_lbl(lbl_path):
    """Read the RGRAM.IMG that belongs to a RGRAM.LBL."""
    lbl_path = Path(lbl_path)
    info = parse_rgram_lbl(lbl_path)

    img_path = lbl_path.with_name(info["image_name"])
    if not img_path.exists():
        # Windows ignores case; this also covers case-sensitive file systems
        image_name_lower = info["image_name"].lower()
        for candidate in lbl_path.parent.iterdir():
            if candidate.name.lower() == image_name_lower:
                img_path = candidate
                break

    if not img_path.exists():
        raise FileNotFoundError(f"没有找到对应的 IMG 文件：{img_path}")

    sample_type = info["sample_type"]
    sample_bits = info["sample_bits"]

    if sample_type == "PC_REAL" and sample_bits == 32:
        dtype = "<f4"  # little-endian float32
    else:
        raise ValueError(f"暂不支持的数据格式：{sample_type}, {sample_bits} bits")

    data = np.fromfile(img_path, dtype=dtype)
    expected_size = info["lines"] * info["samples"]
    if data.size != expected_size:
        raise ValueError(
            f"文件大小不匹配：读取到 {data.size} 个数，"
            f"但 LBL 期望 {expected_size} 个数"
        )

    data = data.reshape((info["lines"], info["samples"]))
    return data, info


def pick_surface_from_data(img, top_ratio=0.50, bottom_ratio=1.00, window=5):
    """Pick the finite maximum in each search column; -1 marks columns without data.

    ``window`` is only validated; it is kept so that older calls still work.
    """
    img = np.asarray(img)
    if img.ndim != 2 or min(img.shape) == 0:
        raise ValueError("Expected a non-empty 2D radargram")
    if not 0 <= top_ratio < bottom_ratio <= 1 or window < 1:
        raise ValueError("Invalid surface search bounds/window")
    y_top, y_bottom = int(img.shape[0] * top_ratio), int(img.shape[0] * bottom_ratio)
    if y_top >= y_bottom:
        raise ValueError("Empty surface search region")
    search = img[y_top:y_bottom]
    finite = np.isfinite(search)
    peaks = np.argmax(np.where(finite, search, -np.inf), axis=0) + y_top
    return np.where(finite.any(axis=0), peaks, -1).astype(np.int32)


def subtract_bottom_noise_mean(data, bottom_ratio=0.10):
    """Estimate the noise mean from the bottom of the image and subtract it from the whole image."""
    if not 0 < bottom_ratio <= 1:
        raise ValueError("bottom_ratio must be in (0, 1]")
    nline, _ = data.shape
    noise_start = int(nline * (1 - bottom_ratio))

    bottom_noise_mask = np.zeros_like(data, dtype=bool)
    bottom_noise_mask[noise_start:, :] = True

    noise_region = data[bottom_noise_mask]
    if noise_region.size == 0:
        raise ValueError("bottom_ratio 太小，无法构造底部噪声区域。")

    finite_noise = noise_region[np.isfinite(noise_region)]
    noise_mean = np.mean(finite_noise, dtype=np.float64) if finite_noise.size else np.nan
    if not np.isfinite(noise_mean):
        raise ValueError("底部噪声均值不是有限数，请检查输入数据。")

    data_corrected = data - noise_mean
    return data_corrected, float(noise_mean), bottom_noise_mask


def make_three_masks_simple(
    img,
    surface,
    bottom_noise_ratio=0.10,
    margin_above=20,
    margin_surface=5,
    reflection_depth=180,
):
    """Three masks: ionosphere, candidate subsurface reflections, bottom noise."""
    nline, nsample = img.shape
    surface = np.asarray(surface).astype(int)

    if surface.shape[0] != nsample:
        raise ValueError(
            f"surface 长度应该等于 nsample={nsample}，"
            f"但现在 surface 长度是 {surface.shape[0]}"
        )

    ionosphere_mask = np.zeros_like(img, dtype=bool)
    reflection_mask = np.zeros_like(img, dtype=bool)
    noise_mask = np.zeros_like(img, dtype=bool)

    # 1. everything above the highest surface point: ionosphere, not of interest
    valid_surface = surface[(surface >= 0) & (surface < nline)]
    surface_top = int(valid_surface.min()) if valid_surface.size else 0
    ignore_end = max(0, surface_top - margin_above)
    ionosphere_mask[:ignore_end, :] = True

    # 2. candidate subsurface region below the surface, column by column
    for x in range(nsample):
        if surface[x] < 0 or surface[x] >= nline:
            continue
        ys = surface[x]
        refl_start = min(nline, ys + margin_surface)
        refl_end = min(nline, ys + reflection_depth)
        reflection_mask[refl_start:refl_end, x] = True

    # 3. a fixed fraction at the bottom of the image: noise
    noise_start = int(nline * (1 - bottom_noise_ratio))
    noise_mask[noise_start:, :] = True

    return ionosphere_mask, reflection_mask, noise_mask


def extract_reflection_matrix(
    data,
    surface,
    margin_surface=5,
    reflection_depth=180,
    fill_value=0.0,
):
    """Cut the subsurface band out of data, aligned on the surface."""
    nline, nsample = data.shape
    surface = np.asarray(surface).astype(int)

    if surface.shape[0] != nsample:
        raise ValueError(
            f"surface 长度应该等于 nsample={nsample}，但现在是 {surface.shape[0]}"
        )

    out_height = reflection_depth - margin_surface
    if out_height <= 0:
        raise ValueError("reflection_depth 必须大于 margin_surface")

    reflection_data = np.full((out_height, nsample), fill_value, dtype=np.float32)
    reflection_valid_mask = np.zeros((out_height, nsample), dtype=bool)

    for x in range(nsample):
        ys = surface[x]
        if ys < 0 or ys >= nline:
            continue
        start_y = ys + margin_surface
        end_y = ys + reflection_depth

        src_start = max(0, start_y)
        src_end = min(nline, end_y)
        if src_start >= src_end:
            continue

        dst_start = src_start - start_y
        dst_end = dst_start + (src_end - src_start)
        reflection_data[dst_start:dst_end, x] = data[src_start:src_end, x]
        reflection_valid_mask[dst_start:dst_end, x] = np.isfinite(data[src_start:src_end, x])

    return reflection_data, reflection_valid_mask


def extract_noise_matrix_from_bottom(
    data,
    target_shape,
    bottom_ratio=0.10,
    random_crop=True,
    seed=None,
    return_metadata=False,
):
    """Noise matrix of size target_shape taken from the bottom noise region."""
    rng = np.random.default_rng(seed)
    if not 0 < bottom_ratio <= 1:
        raise ValueError("bottom_ratio must be in (0, 1]")

    nline, nsample = data.shape
    target_height, target_width = target_shape

    if target_width != nsample:
        raise ValueError(
            f"target_width 应该等于原图宽度 nsample={nsample}，"
            f"但现在 target_width={target_width}"
        )

    noise_start = int(nline * (1 - bottom_ratio))
    bottom_noise_region = data[noise_start:, :]
    noise_height = bottom_noise_region.shape[0]
    if noise_height <= 0:
        raise ValueError("bottom_ratio 太小，无法获得底部噪声区。")

    # crop if the noise region is tall enough, otherwise draw rows with replacement
    if noise_height >= target_height:
        if random_crop:
            max_start = noise_height - target_height
            start = rng.integers(0, max_start + 1)
        else:
            start = noise_height - target_height
        row_idx = np.arange(start, start + target_height)
        noise_data = bottom_noise_region[row_idx, :]
    else:
        row_idx = rng.integers(0, noise_height, size=target_height)
        noise_data = bottom_noise_region[row_idx, :]

    noise_data = np.asarray(noise_data, dtype=np.float32)
    noise_valid = np.isfinite(noise_data)
    if not noise_valid.any():
        raise ValueError("No finite pixels in the sampled noise region")
    noise_mean = np.mean(noise_data[noise_valid], dtype=np.float64)
    noise_data = noise_data - noise_mean
    cleaned = safe_nan_to_num(noise_data)
    if return_metadata:
        return cleaned, noise_valid, (row_idx + noise_start).astype(np.int32)
    return cleaned


def get_track_id_from_path(lbl_path):
    """Track ID from the file name, e.g. S_00172701_RGRAM.LBL -> S_00172701."""
    stem = Path(lbl_path).stem
    stem = re.sub(r"_rgram$", "", stem, flags=re.IGNORECASE)
    return stem.upper()


def safe_nan_to_num(arr, dtype=np.float32):
    """Replace NaN and inf before saving."""
    arr = np.asarray(arr)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def find_rgram_lbl_files(lbl_dir):
    """Find RGRAM .LBL files recursively, without duplicates."""
    lbl_dir = Path(lbl_dir)
    if not lbl_dir.exists():
        raise FileNotFoundError(f"lbl_dir 不存在：{lbl_dir}")

    patterns = ("*_RGRAM.LBL", "*_rgram.lbl")
    found = {}
    for pattern in patterns:
        for path in lbl_dir.rglob(pattern):
            if path.is_file():
                found[path.resolve()] = path

    # mixed-case file names on case-sensitive file systems
    for path in lbl_dir.rglob("*.lbl"):
        if path.is_file() and path.name.lower().endswith("_rgram.lbl"):
            found[path.resolve()] = path

    return sorted(found.values(), key=lambda p: str(p).lower())


def save_dataset_sample(
    out_path,
    reflection,
    noise,
    noisy_reflection,
    mask,
    surface,
    track_id,
    original_shape,
    noise_mean,
    bottom_noise_ratio,
    margin_surface,
    reflection_depth,
    alpha,
    **metadata,
):
    """Save the training sample of one radargram as a compressed npz."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_path,
        reflection=reflection,
        noise=noise,
        noisy_reflection=noisy_reflection,
        mask=mask,
        surface=np.asarray(surface, dtype=np.int32),
        track_id=np.asarray(track_id),
        original_shape=np.asarray(original_shape, dtype=np.int32),
        noise_mean=np.asarray(noise_mean, dtype=np.float32),
        bottom_noise_ratio=np.asarray(bottom_noise_ratio, dtype=np.float32),
        margin_surface=np.asarray(margin_surface, dtype=np.int32),
        reflection_depth=np.asarray(reflection_depth, dtype=np.int32),
        alpha=np.asarray(alpha, dtype=np.float32),
        **metadata,
    )


def _iter_with_progress(items, desc="processing"):
    """Progress bar if tqdm is installed, plain prints otherwise."""
    try:
        from tqdm import tqdm

        return tqdm(items, desc=desc)
    except ImportError:
        total = len(items)

        def generator():
            for idx, item in enumerate(items, start=1):
                print(f"[{idx}/{total}] {item}")
                yield item

        return generator()


def _write_processing_log(log_path, rows):
    fieldnames = [
        "track_id",
        "lbl_path",
        "out_path",
        "status",
        "original_shape",
        "reflection_shape",
        "noise_mean",
        "error_message",
    ]
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def batch_build_dataset(
    lbl_dir,
    out_dir,
    bottom_noise_ratio=0.10,
    margin_surface=5,
    reflection_depth=180,
    alpha=1.0,
    seed=0,
    overwrite=False,
):
    """Process all RGRAM .LBL files: reflection, noise, noisy_reflection, mask and surface for each."""
    lbl_dir = Path(lbl_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lbl_files = find_rgram_lbl_files(lbl_dir)
    print(f"找到 {len(lbl_files)} 个 RGRAM LBL 文件。")

    settings = dict(schema_version=2, surface_method="finite_peak_v2",
                    bottom_noise_ratio=bottom_noise_ratio, margin_surface=margin_surface,
                    reflection_depth=reflection_depth, alpha=alpha, seed=seed)
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    manifest_path = out_dir / "dataset_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["processing_signature"] != signature and not overwrite:
            raise ValueError("Existing dataset has different preprocessing parameters")
    elif any(out_dir.glob("*.npz")) and not overwrite:
        raise ValueError("Existing unversioned data: choose a new output directory")
    manifest_path.write_text(json.dumps({**settings, "processing_signature": signature,
                             "source_dir": str(lbl_dir.resolve()), "status": "building"}, indent=2), encoding="utf-8")
    log_rows = []
    for i, lbl_path in enumerate(_iter_with_progress(lbl_files, desc="RGRAM")):
        track_id = get_track_id_from_path(lbl_path)
        out_path = out_dir / f"{track_id}_dataset.npz"

        row = {
            "track_id": track_id,
            "lbl_path": str(lbl_path),
            "out_path": str(out_path),
            "status": "",
            "original_shape": "",
            "reflection_shape": "",
            "noise_mean": "",
            "error_message": "",
        }

        try:
            if out_path.exists() and not overwrite:
                row["status"] = "skipped_exists"
                log_rows.append(row)
                continue

            data, _ = read_rgram_img_from_lbl(lbl_path)
            original_shape = tuple(data.shape)
            row["original_shape"] = str(original_shape)

            surface = pick_surface_from_data(
                data,
                top_ratio=0.50,
                bottom_ratio=1.00,
                window=5,
            )
            if len(surface) != data.shape[1]:
                raise ValueError(
                    f"surface 长度 {len(surface)} 和图像宽度 {data.shape[1]} 不匹配"
                )

            data_corrected, noise_mean, _ = subtract_bottom_noise_mean(
                data,
                bottom_ratio=bottom_noise_ratio,
            )

            # the three masks are mainly for checking the region definitions
            make_three_masks_simple(
                data_corrected,
                surface,
                bottom_noise_ratio=bottom_noise_ratio,
                margin_surface=margin_surface,
                reflection_depth=reflection_depth,
            )

            reflection_data, reflection_valid_mask = extract_reflection_matrix(
                data_corrected,
                surface,
                margin_surface=margin_surface,
                reflection_depth=reflection_depth,
                fill_value=0.0,
            )
            noise_data, noise_valid, noise_source_rows = extract_noise_matrix_from_bottom(
                data_corrected,
                target_shape=reflection_data.shape,
                bottom_ratio=bottom_noise_ratio,
                random_crop=True,
                seed=seed + int(hashlib.sha256(track_id.encode()).hexdigest()[:8], 16),
                return_metadata=True,
            )

            if reflection_data.shape != noise_data.shape:
                raise ValueError(
                    f"reflection shape {reflection_data.shape} 和 noise shape {noise_data.shape} 不一致"
                )

            reflection_data = safe_nan_to_num(reflection_data, dtype=np.float32)
            noise_data = safe_nan_to_num(noise_data, dtype=np.float32)
            noisy_reflection = safe_nan_to_num(
                reflection_data + float(alpha) * noise_data,
                dtype=np.float32,
            )
            reflection_valid_mask = np.asarray(reflection_valid_mask, dtype=bool)

            if noisy_reflection.shape != reflection_data.shape:
                raise ValueError(
                    f"noisy_reflection shape {noisy_reflection.shape} 和 reflection shape {reflection_data.shape} 不一致"
                )

            print(
                f"{track_id}: original={original_shape}, "
                f"reflection={reflection_data.shape}, noise={noise_data.shape}, "
                f"noisy_reflection={noisy_reflection.shape}"
            )

            save_dataset_sample(
                out_path=out_path,
                reflection=reflection_data,
                noise=noise_data,
                noisy_reflection=noisy_reflection,
                mask=reflection_valid_mask,
                surface=surface,
                track_id=track_id,
                original_shape=original_shape,
                noise_mean=noise_mean,
                bottom_noise_ratio=bottom_noise_ratio,
                margin_surface=margin_surface,
                reflection_depth=reflection_depth,
                alpha=alpha,
                noise_mask=noise_valid,
                noise_source_rows=noise_source_rows,
                surface_valid=(surface >= 0),
                schema_version=np.asarray(2, dtype=np.int32),
                processing_signature=np.asarray(signature),
                source_lbl=np.asarray(str(lbl_path.resolve())),
            )

            row["status"] = "success"
            row["reflection_shape"] = str(reflection_data.shape)
            row["noise_mean"] = noise_mean
        except Exception as exc:
            row["status"] = "failed"
            row["error_message"] = repr(exc)
            print(f"处理失败，已跳过：{lbl_path} -> {exc}")

        log_rows.append(row)

    log_path = out_dir / "processing_log.csv"
    _write_processing_log(log_path, log_rows)
    print(f"处理完成。日志已保存到：{log_path}")

    manifest_path.write_text(json.dumps({**settings, "processing_signature": signature,
        "source_dir": str(lbl_dir.resolve()), "status": "complete" if all(r["status"] != "failed" for r in log_rows) else "failed",
        "num_files": len(log_rows), "num_failed": sum(r["status"] == "failed" for r in log_rows)}, indent=2), encoding="utf-8")
    return log_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build versioned surface-aligned radar samples")
    parser.add_argument("--lbl_dir", default="rgram")
    parser.add_argument("--out_dir", default="data/processed_v2")
    parser.add_argument("--bottom_noise_ratio", type=float, default=0.10)
    parser.add_argument("--margin_surface", type=int, default=5)
    parser.add_argument("--reflection_depth", type=int, default=180)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    rows = batch_build_dataset(**vars(parser.parse_args()))
    if not rows or any(row["status"] == "failed" for row in rows):
        raise SystemExit("Dataset build incomplete; inspect processing_log.csv")
