"""Review pictures for the ice-body mask, with the previous automatic mask for comparison.

  <track>_review.png  quick look: the rows around the ice only, averaged over a few columns
                      and two rows; old mask in the upper panel, new mask in the lower one
  <track>_full.png    the whole radargram at original resolution, one pixel per sample, with
                      the boundaries of both masks and no text on it
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data_process import read_rgram_img_from_lbl
from roi_editor.batch import catalog
from roi_editor.export import raster_boundaries
from roi_editor.icebody import PARAMS, propose_icebody

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OLD = ROOT / 'outputs/roi_connected_batch_20261111'
DEFAULT_SPLIT = ROOT / 'runs/sharad_v2_20260924_160/split.json'
YELLOW, CYAN, GREEN, MAGENTA, TINT = (255, 213, 106), (50, 224, 206), (124, 252, 90), (255, 79, 216), (60, 200, 180)
BACKGROUND, INK, INK_SOFT = (19, 35, 31), (228, 242, 237), (184, 206, 198)
DISPLAY_LOG10 = (-0.25, 1.20)                 # shown range of log10(power / noise level), same for every track


def _font(size):
    for name in ('C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/simhei.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _grey(relative):
    low, high = DISPLAY_LOG10
    with np.errstate(divide='ignore', invalid='ignore'):
        shown = (np.log10(relative) - low) / (high - low)
    return (np.clip(np.nan_to_num(shown, nan=0., neginf=0., posinf=1.), 0, 1) * 255).astype(np.uint8)


def old_regions(batch_root, track):
    """Dense boundaries of the previous automatic mask, or an empty list when the track has none."""
    folders = sorted(p for p in (Path(batch_root) / track).glob('*/annotation.json'))
    if not folders:
        return []
    annotation = json.loads(folders[-1].read_text(encoding='utf-8'))
    result = []
    for region in annotation['regions']:
        top, bottom = raster_boundaries(region)
        result.append(dict(x0=int(region['x0']), x1=int(region['x1']), top=top, bottom=bottom,
                           inferred=np.zeros(len(top), bool)))
    return result


def _panel(grey, regions, y0, fx, fy, new):
    """One reduced panel: tinted mask, yellow top, bottom in cyan (old) or green / magenta (new)."""
    rows, columns = grey.shape
    picture = np.stack([grey] * 3, axis=2).astype(np.float32)
    lines = []
    for region in regions:
        x = np.arange(region['x0'], region['x1'])
        cx = x // fx
        keep = cx < columns
        x, cx = x[keep], cx[keep]
        top = (region['top'][keep] - y0) / fy
        bottom = (region['bottom'][keep] - y0) / fy
        for c in np.unique(cx):
            sel = cx == c
            a, b = int(np.clip(top[sel].mean(), 0, rows)), int(np.clip(bottom[sel].mean(), 0, rows))
            picture[a:b, c] = picture[a:b, c] * 0.80 + np.array(TINT) * 0.20
        lines.append((cx, top, YELLOW))
        if new:
            flags = region['inferred'][keep]
            for colour, wanted in ((GREEN, False), (MAGENTA, True)):
                lines.append((np.where(flags == wanted, cx, -1), bottom, colour))
        else:
            lines.append((cx, bottom, CYAN))
    image = Image.fromarray(picture.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for cx, values, colour in lines:
        start = None
        for i in range(len(cx) + 1):
            inside = i < len(cx) and cx[i] >= 0
            if inside and start is None:
                start = i
            if not inside and start is not None:
                points = list(zip(cx[start:i].tolist(), values[start:i].tolist()))
                if len(points) > 1:
                    draw.line(points, fill=colour, width=2)
                start = None
    return image


def reduced_view(raw, floor, surface, regions):
    """Grey picture of the rows around the ice, averaged over fx columns and fy rows: (grey, y0, y1, fx, fy)."""
    height, width = raw.shape
    fx, fy = int(np.ceil(width / 1800)), 2
    bottoms = [int(r['bottom'].max()) for r in regions] or [int(surface.max()) + 300]
    y0 = max(0, (int(surface.min()) - 120) // fy * fy)
    y1 = min(height, max(bottoms) + 220)
    y1 = y0 + (y1 - y0) // fy * fy
    columns = width // fx
    relative = raw[y0:y1, :columns * fx] / floor[None, :columns * fx]
    good = np.isfinite(relative) & (relative > 0)
    grouped = np.where(good, relative, 0.).reshape((y1 - y0) // fy, fy, columns, fx)
    count = good.reshape((y1 - y0) // fy, fy, columns, fx).sum(axis=(1, 3))
    grey = _grey(np.where(count > 0, grouped.sum(axis=(1, 3)) / np.maximum(count, 1), np.nan))
    return grey, y0, y1, fx, fy


def new_mask_panel(raw, floor, surface, new):
    """The reduced picture with the new mask only and no text, for thumbnails."""
    grey, y0, _, fx, fy = reduced_view(raw, floor, surface, new)
    return _panel(grey, new, y0, fx, fy, True)


def review_sheet(path, raw, floor, surface, old, new, track, split):
    """Old mask above, new mask below. Saved to `path` when given; the picture is returned."""
    width = raw.shape[1]
    grey, y0, y1, fx, fy = reduced_view(raw, floor, surface, old + new)
    rows, columns = grey.shape
    left, head, title, ticks, foot = 78, 50, 34, 30, 70
    canvas = Image.new('RGB', (left + columns + 24, head + 2 * (title + rows + ticks) + foot), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((left, 10), f'{track}（{split}）　新旧 mask 对比', fill=INK, font=_font(24))
    top = head
    for name, regions, is_new in (('旧 mask：自动连通，下界取最深的被检出层再加 30 行', old, False),
                                  ('新 mask：冰体范围内，地表下 5 行到冰底界面', new, True)):
        draw.text((left, top + 4), name, fill=INK, font=_font(19))
        canvas.paste(_panel(grey, regions, y0, fx, fy, is_new), (left, top + title))
        for row in range((y0 // 200 + 1) * 200, y1, 200):
            y = top + title + (row - y0) // fy
            draw.text((8, y - 10), str(row), fill=INK_SOFT, font=_font(15))
            draw.line((left - 6, y, left - 1, y), fill=INK_SOFT)
        step = 500 if width <= 4000 else 1000
        for column in range(0, width, step):
            x = left + column // fx
            draw.line((x, top + title + rows, x, top + title + rows + 5), fill=INK_SOFT)
            draw.text((x - 12, top + title + rows + 7), str(column), fill=INK_SOFT, font=_font(15))
        top += title + rows + ticks
    draw.text((left, top + 6), '黄线：上界　　青线：旧下界　　绿线：新下界，界面看得见　　品红线：新下界，推测段　　浅色区域：mask 选中的范围',
              fill=INK_SOFT, font=_font(16))
    draw.text((left, top + 34), f'坐标是原图的行号（纵）和列号（横）。为了能一眼看全，横向每 {fx} 列、纵向每 {fy} 行取了平均，只显示冰体附近的行；'
                               '这不是原始分辨率的图。', fill=INK_SOFT, font=_font(16))
    if path is not None:
        canvas.save(path)
    return canvas


def full_picture(path, raw, floor, old, new):
    """Whole radargram, one pixel per sample, as a palette PNG: 250 greys plus the boundary colours."""
    grey = (_grey(raw / floor[None, :]).astype(np.uint16) * 249 // 255).astype(np.uint8)
    height = grey.shape[0]

    def trace(columns, rows, colour, thick):
        for offset in range(thick):
            r = np.clip(rows + offset, 0, height - 1)
            grey[r, columns] = colour

    for region in old:
        x = np.arange(region['x0'], region['x1'])
        trace(x, region['bottom'], 251, 1)
    for region in new:
        x = np.arange(region['x0'], region['x1'])
        trace(x, region['top'], 250, 2)
        trace(x[~region['inferred']], region['bottom'][~region['inferred']], 252, 2)
        trace(x[region['inferred']], region['bottom'][region['inferred']], 253, 2)
    image = Image.fromarray(grey, mode='P')
    palette = [value for level in range(250) for value in (round(level * 255 / 249),) * 3]
    for colour in (YELLOW, CYAN, GREEN, MAGENTA, (0, 0, 0), (0, 0, 0)):
        palette += list(colour)
    image.putpalette(palette)
    image.save(path)


def describe(region):
    notes = []
    if region['inferred_fraction'] > 0.4:
        notes.append('冰底有四成以上是推测的')
    if not region['ground_reference']['left'] and not region['ground_reference']['right']:
        notes.append('两侧都没有地面可参照')
    if region['touches_track_edge']:
        notes.append('冰体延伸到了轨迹的端点')
    if region['contains_data_gap']:
        notes.append('内部有数据缺失的列')
    return notes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tracks', nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data_root', type=Path, default=ROOT / 'rgram')
    parser.add_argument('--split', type=Path, default=DEFAULT_SPLIT)
    parser.add_argument('--old_batch', type=Path, default=DEFAULT_OLD)
    parser.add_argument('--no_full', action='store_true', help='skip the original-resolution pictures')
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    sources = catalog(args.data_root, args.split)
    summary = []
    for track in args.tracks:
        source, split = sources[track]
        raw, _ = read_rgram_img_from_lbl(source)
        result = propose_icebody(raw)
        old = old_regions(args.old_batch, track)
        new = result['regions']
        review_sheet(args.out / f'{track}_review.png', raw, result['floor'], result['surface'], old, new, track, split)
        if not args.no_full:
            full_picture(args.out / f'{track}_full.png', raw, result['floor'], old, new)
        entry = dict(track=track, split=split, shape=list(raw.shape),
                     old=[dict(x0=r['x0'], x1=r['x1'], median_rows=int(np.median(r['bottom'] - r['top']))) for r in old],
                     new=[dict(x0=r['x0'], x1=r['x1'], median_rows=int(np.median(r['bottom'] - r['top'])),
                               inferred_fraction=round(r['inferred_fraction'], 3),
                               ground_reference=r['ground_reference'],
                               base_above_ground_rows=None if r['base_above_ground_rows'] is None
                               else round(r['base_above_ground_rows'], 1),
                               touches_track_edge=r['touches_track_edge'],
                               contains_data_gap=r['contains_data_gap'], check=describe(r)) for r in new])
        summary.append(entry)
        print(f"{track}: old {[(r['x0'], r['x1']) for r in entry['old']]} -> new "
              f"{[(r['x0'], r['x1'], r['inferred_fraction']) for r in entry['new']]}", flush=True)
    (args.out / 'summary.json').write_text(
        json.dumps(dict(parameters=PARAMS, tracks=summary), ensure_ascii=False, indent=1) + '\n',
        encoding='utf-8', newline='\n')
    lines = ['# 冰体 mask 试跑：新旧对比', '', '行数指每列上下界之间的行数，取中位数。“推测”指下界里没有看到界面、靠两侧连过去的那部分。', '',
             '| 轨迹 | 划分 | 旧 mask 的列范围 | 新 mask 的列范围 | 厚度中位数（行） | 下界推测的比例 | 需要留意 |', '|---|---|---|---|---:|---:|---|']
    for entry in summary:
        old_text = '、'.join(f"{r['x0']}–{r['x1']}" for r in entry['old']) or '无'
        for region in entry['new'] or [None]:
            if region is None:
                lines.append(f"| {entry['track']} | {entry['split']} | {old_text} | 无 | — | — | 没有找到冰体 |")
            else:
                lines.append(f"| {entry['track']} | {entry['split']} | {old_text} | {region['x0']}–{region['x1']} | "
                             f"{region['median_rows']} | {region['inferred_fraction']:.0%} | {'；'.join(region['check']) or '—'} |")
    (args.out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
