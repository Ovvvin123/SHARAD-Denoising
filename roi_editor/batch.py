"""Run the connected-ROI proposal over all tracks. Results are stored per track and the run can be resumed."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data_process import read_rgram_img_from_lbl
from roi_editor.connected import propose_connected
from roi_editor.export import check_track, display_image, export_annotation, validate_regions

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'outputs/roi_connected_batch_20261111'


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.05)


def font(size):
    for name in ('C:/Windows/Fonts/arial.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def render_overview(raw, proposal, folder, track, split, status):
    """Downsized overview of the whole track (display only)."""
    h, w = raw.shape
    regions = proposal.get('regions', [])
    view = proposal.get('view_bbox', [0, h//2, w, h])
    y0, y1 = max(0, int(view[1])), min(h, int(view[3]))
    if regions:
        y0 = max(0, min(y0, int(min(p[1] for r in regions for p in r['top']))-40))
        y1 = min(h, max(y1, int(max(p[1] for r in regions for p in r['bottom']))+80))
    y1 = max(y0+1, y1)
    image_width, image_height = 1800, 560
    left, top = 55, 52
    canvas = Image.new('RGB', (image_width+70, image_height+94), '#13231f')
    picture = display_image(raw[y0:y1], max_width=image_width).resize((image_width, image_height), Image.Resampling.BILINEAR).convert('RGB')
    canvas.paste(picture, (left, top))
    overlay = Image.new('RGBA', canvas.size)
    fill = ImageDraw.Draw(overlay)
    xy = lambda p: (left + p[0]/w*image_width, top+(p[1]-y0)/(y1-y0)*image_height)
    for region in regions:
        polygon = [xy(p) for p in region['top']]
        polygon += [xy([region['x1'], region['top'][-1][1]]), xy([region['x1'], region['bottom'][-1][1]])]
        polygon += [xy(p) for p in reversed(region['bottom'])]
        fill.polygon(polygon, fill=(39, 217, 188, 18))
    canvas = Image.alpha_composite(canvas.convert('RGBA'), overlay).convert('RGB')
    draw = ImageDraw.Draw(canvas)
    conn = proposal.get('detector', {}).get('connection', {})
    for a, b in conn.get('gap_intervals', []):
        xa, xb = left+a/w*image_width, left+b/w*image_width
        draw.rectangle((xa, top, xb, top+6), fill='#f29d38')
    for region in regions:
        for key, color in (('top', '#ffd56a'), ('bottom', '#32e0ce')):
            draw.line([xy(p) for p in region[key]], fill=color, width=2)
        for x in (region['x0'], region['x1']):
            xx = left+x/w*image_width
            draw.line((xx, top, xx, top+image_height), fill='#2b8a78', width=1)
    n = conn.get('candidate_count', len(regions))
    title = f'{track}   |   {split}   |   {n} candidates -> {len(regions)} connected ROI   |   {status} (unreviewed)'
    draw.text((left, 12), title, fill='#e4f2ed', font=font(22))
    for y in np.linspace(y0, y1, 6):
        yy = top+(y-y0)/(y1-y0)*image_height
        draw.text((3, yy-8), str(int(y)), fill='#b8cec6', font=font(15))
    for x in np.linspace(0, w, 7):
        xx = left+x/w*image_width
        draw.text((min(left+image_width-35, xx), top+image_height+7), str(int(x)), fill='#b8cec6', font=font(15))
    draw.text((left, top+image_height+27), 'Original columns / rows     YELLOW: upper boundary     CYAN: connected lower boundary     ORANGE top bar: bridged gaps', fill='#b8cec6', font=font(15))
    canvas.save(folder/'overview.jpg', quality=90)
    thumb = canvas.resize((935, 327), Image.Resampling.LANCZOS)
    thumb.save(folder/'thumb.jpg', quality=85)


def render_failed(folder, track, error):
    image = Image.new('RGB', (935, 327), '#26332e')
    draw = ImageDraw.Draw(image)
    draw.text((32, 40), f'{track} - processing failed', fill='#ffd39b', font=font(26))
    for i, start in enumerate(range(0, min(len(error), 210), 70)):
        draw.text((32, 95+28*i), error[start:start+70], fill='#d4dfd9', font=font(17))
    image.save(folder/'overview.jpg', quality=90)
    image.save(folder/'thumb.jpg', quality=85)


def catalog(data_root, split_path):
    split = {}
    data = json.loads(Path(split_path).read_text(encoding='utf-8'))
    for group, names in data['files'].items():
        for name in names:
            track = Path(name).stem.removesuffix('_dataset').upper()
            if track in split:
                raise ValueError(f'Duplicate split entry: {track}')
            split[track] = group
    result = {}
    for path in sorted(Path(data_root).iterdir()):
        if path.name.lower().endswith('_rgram.lbl'):
            track = check_track(path.name[:-10].upper())
            result[track] = (path, split.get(track, 'unknown'))
    return result


def manifest_item(record):
    proposal = record.get('proposal') or {}
    conn = proposal.get('detector', {}).get('connection', {})
    track = record['track']
    return dict(track=track, split=record['source_split'], status=record['status'],
        candidate_count=conn.get('candidate_count', 0),
        connected_gap_columns=conn.get('connected_gap_columns', 0),
        largest_gap_columns=conn.get('largest_gap_columns', 0),
        flags=proposal.get('review_reasons', []),
        thumbnail_url=f'/api/batch-image?track={track}&kind=thumb',
        preview_url=f'/api/batch-image?track={track}&kind=preview',
        editor_url=f'/?track={track}', error=record.get('error'),
        processing_seconds=record.get('processing_seconds'))


def process_track(track, source, split, output_root):
    started = time.monotonic()
    folder = Path(output_root)/track
    folder.mkdir(parents=True, exist_ok=True)
    result = dict(track=track, source_split=split, status='failed', shape=None, proposal=None, export=None)
    try:
        if shutil.disk_usage(output_root).free < 8*1024**3:
            raise OSError('Less than 8 GiB free; stopped writing large radar crops')
        raw, _ = read_rgram_img_from_lbl(source)
        result['shape'] = list(raw.shape)
        proposal = propose_connected(raw)
        result['proposal'] = proposal
        if proposal['regions']:
            validate_regions(proposal['regions'], raw.shape)
            exported = export_annotation(raw, track, split, source, proposal['regions'], output_root,
                detector=proposal['detector'], reviewed=False, annotation_status='automatic_unreviewed',
                notes='Automatically connected candidate regions using the user-specified continuous polar-cap prior; inspect in the gallery and edit exceptions.')
            result['export'] = exported
            result['status'] = 'automatic'
        else:
            result['status'] = 'no_candidate'
        render_overview(raw, proposal, folder, track, split, result['status'])
    except Exception as error:
        result['status'] = 'failed'
        result['error'] = str(error)
        result['traceback'] = traceback.format_exc()
        render_failed(folder, track, str(error))
    result['processing_seconds'] = round(time.monotonic()-started, 3)
    result['completed_at'] = now()
    write_json(folder/'result.json', result)
    return result


def run(args):
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sources = catalog(args.data_root, args.split)
    selected = args.tracks or sorted(sources)
    if len(set(selected)) != len(selected) or any(track not in sources for track in selected):
        raise ValueError('Unknown or duplicate track identifiers')
    module = Path(__file__).parent
    code_files = ['connected.py', 'detection_core.py', 'detector.py']
    hashes = {name: hashlib.sha256((module/name).read_bytes()).hexdigest() for name in code_files}
    config = dict(algorithm_sha256=hashes, context_padding=32, background_weight=.1,
                  source_root=str(args.data_root.resolve()), split_path=str(args.split.resolve()),
                  annotation_status='automatic_unreviewed')
    config_file = output/'run_config.json'
    if config_file.exists():
        if not args.resume:
            raise FileExistsError('Batch already exists; pass --resume or choose a new --out')
        if json.loads(config_file.read_text(encoding='utf-8')) != config:
            raise ValueError('Existing batch algorithm/config differs; choose a new output directory')
    else:
        write_json(config_file, config)
        snapshot = output/'source_snapshot'
        snapshot.mkdir(exist_ok=True)
        for name in code_files+['batch.py', 'export.py']:
            shutil.copy2(module/name, snapshot/name)
    results = {}
    if args.resume:
        for track in selected:
            path = output/track/'result.json'
            if path.exists():
                record = json.loads(path.read_text(encoding='utf-8'))
                if record['status'] != 'failed' or not args.retry_failed:
                    if record.get('export'):
                        base = output/track/record['export']['version']
                        if not all((base/name).is_file() for name in record['export']['files']):
                            continue
                    if (output/track/'overview.jpg').exists() and (output/track/'thumb.jpg').exists():
                        results[track] = record
    pending = [track for track in selected if track not in results]
    started = time.monotonic()

    def publish(status):
        items = [manifest_item(results[t]) for t in selected if t in results]
        counts = {k: sum(i['status'] == k for i in items) for k in ('automatic', 'no_candidate', 'failed')}
        summary = dict(batch_id=output.name, status=status, total=len(selected), processed=len(items),
            counts=counts, updated_at=now(), output_root=str(output), items=items,
            annotation_status='automatic_unreviewed', source_pixels_modified=False,
            completed_this_run=len(results)-(len(selected)-len(pending)), elapsed_seconds=round(time.monotonic()-started, 1))
        write_json(output/'batch_summary.json', summary)
        return summary

    publish('running')
    print(f'Batch {output.name}: {len(selected)} tracks, {len(pending)} pending, workers={args.workers}', flush=True)
    last_publish = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_track, t, *sources[t], output): t for t in pending}
            for future in as_completed(futures):
                track = futures[future]
                record = future.result()
                results[track] = record
                if len(results) % 10 == 0 or time.monotonic()-last_publish > 10 or len(results) == len(selected):
                    summary = publish('running')
                    last_publish = time.monotonic()
                    print(f'{len(results)}/{len(selected)} {summary["counts"]} last={track} {record["processing_seconds"]}s', flush=True)
    except BaseException:
        publish('interrupted')
        raise
    summary = publish('complete')
    print(json.dumps({k:v for k,v in summary.items() if k != 'items'}, ensure_ascii=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'rgram')
    parser.add_argument('--split', type=Path, default=ROOT/'runs/sharad_v2_20260924_160/split.json')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--tracks', nargs='+')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('--workers must be in 1..8')
    run(args)


if __name__ == '__main__':
    main()
