"""Validate original-coordinate annotations and export unmodified observations.

Pixel convention: x0 <= x < x1 and top(x) <= row < bottom(x).
Curves are piecewise linear; their raster boundaries use ceil, without resampling
the radar data. A human ROI annotation is not a denoising clean target.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCHEMA = "radar_roi_annotation_v1"


def check_track(track):
    if not isinstance(track, str) or not re.fullmatch(r"S_\d{8}", track):
        raise ValueError("无效的轨迹编号")
    return track


def integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value != int(value):
        raise ValueError(f"{name} 必须是整数")
    return int(value)


def raster_boundaries(region):
    xx = np.arange(region["x0"], region["x1"])
    arrays = []
    for key in ("top", "bottom"):
        points = np.asarray(region[key], dtype=np.float64)
        arrays.append(np.ceil(np.interp(xx, points[:, 0], points[:, 1])).astype(np.int32))
    return tuple(arrays)


def validate_regions(regions, shape):
    h, w = shape
    if not isinstance(regions, list) or not 1 <= len(regions) <= 100:
        raise ValueError("请保留 1–100 个选区再保存")
    clean = []
    ids = set()
    for index, item in enumerate(regions, 1):
        if not isinstance(item, dict):
            raise ValueError("选区格式错误")
        x0 = integer(item.get("x0"), "左边界")
        x1 = integer(item.get("x1"), "右边界")
        if not 0 <= x0 < x1 <= w or x1 - x0 < 2:
            raise ValueError(f"选区 {index} 的横向范围超出图像或不足两列")
        ident = str(item.get("id", f"region-{index}"))
        if len(ident) > 80 or ident in ids:
            raise ValueError("选区编号过长或重复")
        ids.add(ident)
        region = dict(id=ident, x0=x0, x1=x1)
        for key in ("top", "bottom"):
            try:
                pts = np.asarray(item.get(key), dtype=np.float64)
            except (TypeError, ValueError):
                raise ValueError(f"选区 {index} 的边界点格式错误") from None
            if pts.ndim != 2 or pts.shape[1] != 2 or not 2 <= len(pts) <= 2048 or not np.isfinite(pts).all():
                raise ValueError(f"选区 {index} 的边界需要 2–2048 个有限坐标点")
            if pts[0, 0] != x0 or pts[-1, 0] != x1 - 1 or np.any(np.diff(pts[:, 0]) <= 0):
                raise ValueError(f"选区 {index} 的边界点必须从 x0 排列至 x1−1")
            if np.any(pts[:, 1] < 0) or np.any(pts[:, 1] > h):
                raise ValueError(f"选区 {index} 的边界超出图像高度")
            region[key] = pts.tolist()
        # Check both continuous knots and the sampled mask, including ceil effects.
        knots = np.unique(np.r_[np.asarray(region['top'])[:, 0], np.asarray(region['bottom'])[:, 0]])
        top = np.asarray(region['top']); bottom = np.asarray(region['bottom'])
        if np.any(np.interp(knots, top[:, 0], top[:, 1]) >= np.interp(knots, bottom[:, 0], bottom[:, 1])):
            raise ValueError(f"选区 {index} 的上、下边界交叉")
        tt, bb = raster_boundaries(region)
        if np.any(tt >= bb) or np.any(tt < 0) or np.any(bb > h):
            raise ValueError(f"选区 {index} 中存在空列或交叉边界；每列至少保留一个像素")
        clean.append(region)
    return clean


def display_image(raw, max_width=3000):
    """Log-power display only. Exported input_raw never goes through this path."""
    stride = max(1, int(math.ceil(raw.shape[1] / max_width)))
    shown = raw[:, ::stride]
    sample = raw[::4, ::4]
    positive = sample[np.isfinite(sample) & (sample > 0)]
    if len(positive):
        low, high = np.percentile(positive, [1, 99.7])
        low = max(float(low), 1e-30)
        high = max(float(high), low * 1.01)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            pixels = (np.log10(np.maximum(shown, low)) - np.log10(low)) / (np.log10(high) - np.log10(low))
    else:
        finite = sample[np.isfinite(sample)]
        low, high = np.percentile(finite, [1, 99]) if len(finite) else (0, 1)
        pixels = (shown - low) / max(float(high - low), 1e-10)
    pixels = np.nan_to_num(pixels, nan=0, posinf=1, neginf=0)
    return Image.fromarray((np.clip(pixels, 0, 1) * 255).astype(np.uint8))


def export_annotation(raw, track, source_split, source_lbl, regions, output_root,
                      context_padding=32, background_weight=.1, notes="", detector=None,
                      reviewed=False, annotation_status="human_reviewed"):
    if annotation_status not in ("human_reviewed", "automatic_unreviewed"):
        raise ValueError("无效的标注来源")
    if annotation_status == "human_reviewed" and reviewed is not True:
        raise ValueError("请先确认已检查左右范围和上下边界")
    if annotation_status == "automatic_unreviewed" and reviewed is not False:
        raise ValueError("自动结果不能标记为已人工检查")
    track = check_track(track)
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.dtype.kind != "f":
        raise ValueError("原始雷达数据必须是二维浮点数组")
    regions = validate_regions(regions, raw.shape)
    padding = integer(context_padding, "上下文边距")
    if not 0 <= padding <= 512:
        raise ValueError("上下文边距必须在 0–512 像素之间")
    if isinstance(background_weight, bool) or not isinstance(background_weight, (float, int)) or not math.isfinite(background_weight) or not 0 <= background_weight <= 1:
        raise ValueError("ROI 外权重必须在 0–1 之间")
    if source_split not in ("train", "val", "test", "unknown"):
        raise ValueError("无效的数据集划分")
    if not isinstance(notes, str) or len(notes) > 10000:
        raise ValueError("备注最长 10000 字符")
    saved_at = datetime.now(timezone.utc)
    version = saved_at.strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
    root = Path(output_root).resolve()
    parent = root / track
    parent.mkdir(parents=True, exist_ok=True)
    # Publish a directory only after all files are complete. Existing versions stay intact.
    staging = parent / (".pending_" + version)
    target = parent / version
    staging.mkdir()
    metadata = dict(schema=SCHEMA, track=track, source_split=source_split,
                    source_lbl=str(Path(source_lbl).resolve()), original_shape=list(raw.shape),
                    source_dtype=str(raw.dtype), saved_at=saved_at.isoformat(), version=version,
                    annotation_status=annotation_status, reviewed=reviewed, regions=regions,
                    context_padding=padding, background_weight=float(background_weight), notes=notes,
                    coordinate_convention="original pixel indices; x0 <= x < x1; top(x) <= row < bottom(x); linear interpolation, ceil raster boundaries",
                    source_pixels_modified=False, resampled=False, flattened=False,
                    observation_kind="raw_radar_backscatter_power", ground_truth_available=False,
                    current_loader_drop_in_compatible=False, training_data_updated=False,
                    mask_semantics=dict(annotation_mask="geometric ROI", valid_mask="finite raw samples",
                                        roi_mask="annotation_mask AND valid_mask", loss_weight="1 inside roi_mask; background_weight outside ROI if valid; 0 if invalid",
                                        bridge_mask="valid ROI pixels in horizontally interpolated gaps between original detected intervals"),
                    detector=detector, exports=[])
    files = []
    try:
        h, w = raw.shape
        for index, region in enumerate(regions, 1):
            tt, bb = raster_boundaries(region)
            x0 = max(0, region['x0'] - padding); x1 = min(w, region['x1'] + padding)
            y0 = max(0, int(tt.min()) - padding); y1 = min(h, int(bb.max()) + padding)
            crop = raw[y0:y1, x0:x1].copy()
            valid = np.isfinite(crop)
            annotation = np.zeros(crop.shape, dtype=bool)
            yy = np.arange(y0, y1)[:, None]
            annotation[:, region['x0']-x0:region['x1']-x0] = (yy >= tt) & (yy < bb)
            roi = annotation & valid
            if not roi.any():
                raise ValueError(f"选区 {index} 没有有效样本，请调整范围")
            weight = np.where(valid, np.where(roi, 1., background_weight), 0.).astype(np.float32)
            bridge_columns = np.zeros(x1-x0, dtype=bool)
            for a, b in (detector or {}).get('connection', {}).get('gap_intervals', []):
                a = max(x0, int(a)); b = min(x1, int(b))
                if a < b:
                    bridge_columns[a-x0:b-x0] = True
            bridge = roi & bridge_columns[None, :]
            stem = f"region_{index:03d}"
            filename = stem + ".npz"
            np.savez_compressed(staging / filename, input_raw=crop, valid_mask=valid,
                annotation_mask=annotation, roi_mask=roi, loss_weight=weight, bridge_mask=bridge,
                bbox_xyxy_exclusive=np.array([x0, y0, x1, y1], np.int32),
                crop_origin_xy=np.array([x0, y0], np.int32),
                region_x_range_exclusive=np.array([region['x0'], region['x1']], np.int32),
                top_row_original=tt, bottom_row_original=bb,
                top_control_points_original=np.asarray(region['top'], np.float64),
                bottom_control_points_original=np.asarray(region['bottom'], np.float64),
                original_shape=np.array(raw.shape, np.int32), source_split=np.array(source_split),
                source_track=np.array(track), annotation_status=np.array(annotation_status),
                reviewed=np.array(reviewed), schema=np.array(SCHEMA))
            # Small review artifacts; only these displays are scaled.
            preview = display_image(crop, max_width=max(crop.shape)).convert("RGB")
            overlay = np.asarray(preview).copy()
            overlay[roi] = (.78 * overlay[roi] + .22 * np.array([38, 209, 190])).astype(np.uint8)
            preview = Image.fromarray(overlay)
            draw = ImageDraw.Draw(preview)
            for key, color in (("top", "#f8cf62"), ("bottom", "#33e5d2")):
                pts = [(x-x0, y-y0) for x, y in region[key]]
                draw.line(pts, fill=color, width=2)
            preview.thumbnail((1600, 900))
            preview.save(staging / (stem + "_preview.png"))
            mask_png = Image.fromarray(roi.astype(np.uint8) * 255)
            mask_png.save(staging / (stem + "_mask.png"))
            files.extend([filename, stem + "_mask.png", stem + "_preview.png"])
            metadata['exports'].append(dict(region_id=region['id'], file=filename,
                bbox_xyxy_exclusive=[x0, y0, x1, y1], shape=list(crop.shape),
                roi_valid_samples=int(roi.sum()), invalid_samples=int((~valid).sum())))
        files.append("annotation.json")
        (staging / "annotation.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        staging.rename(target)
    except Exception:
        # Only our unique staging directory can be removed, never an existing annotation.
        if staging.is_dir() and staging.parent.resolve() == parent.resolve() and staging.name.startswith('.pending_'):
            shutil.rmtree(staging)
        raise
    return dict(version=version, output_dir=str(target), files=files, saved_at=metadata['saved_at'])
