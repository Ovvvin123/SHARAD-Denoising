"""Ice-body masks for all tracks, in the same annotation format as the connected batch.

Per track: result.json, overview.jpg (old mask above, new mask below), thumb.jpg and,
if an ice body was found, a version folder with annotation.json, one NPZ per region,
mask and preview PNG. The gallery, the editor and roi_training.prepare read this layout.

  run        process tracks (resumable)
  verify     check every export against its boundaries, write training_candidates.json
  attention  list the tracks worth a manual look (attention.md / .json); masks stay as they are
  prune      remove the listed tracks from the batch, recorded in removed_tracks.md / .json
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
import traceback
import zipfile

import numpy as np
from PIL import Image

from data_process import parse_rgram_lbl, read_rgram_img_from_lbl
from roi_editor import icebody_preview as preview
from roi_editor.batch import catalog, now, write_json
from roi_editor.detector import simplify_boundary
from roi_editor.export import export_annotation, raster_boundaries, validate_regions
from roi_editor.icebody import PARAMS, _runs, propose_icebody

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'outputs/roi_icebody_batch_20261115'
DEFAULT_OLD = ROOT / 'outputs/roi_connected_batch_20261111'
DETECTOR = 'icebody_v1'
CODE_FILES = ('icebody.py', 'detection_core.py', 'detector.py', 'export.py', 'batch_icebody.py')

# Flags for a manual check. The weights come from two spot checks of the first full batch
# (about 250 tracks): a flag that more often went with a wrong mask weighs more.
# The four light ones at the end cannot reach LISTED_FROM together.
LISTED_FROM = 30   # total weight from which a track is listed
LIKELY_WRONG = 80  # from here on it is listed first, as probably wrong
RULE = dict(region_almost_all_inferred=0.8, region_mostly_inferred=0.6, region_partly_inferred=0.3,
            track_inferred_share=0.4, track_partly_inferred_share=0.2, inferred_stretch_columns=200,
            covers_previous=0.5, narrower_than_previous=0.8, wider_than_previous=2.0)
# flag -> (weight, meaning)
FLAGS = {
    'processing_failed': (100, '处理失败'),
    'data_gap_inside_ice_body': (90, '选区跨过了没有数据的空白列（已知缺陷：这些列不该在 mask 里）'),
    'no_ice_body_but_previous_mask_had_one': (90, '新算法没有找到冰体，而旧 mask 有选区'),
    'region_base_almost_all_inferred': (80, '有选区的冰底八成以上是推测的（抽查中这类选区大多有问题）'),
    'covers_less_than_half_of_previous_mask': (80, '新 mask 覆盖不到旧 mask 列范围的一半'),
    'narrower_than_previous_mask': (50, '新 mask 的列数不到旧 mask 的八成（多数是旧 mask 多选了，少数是新算法漏了）'),
    'region_base_mostly_inferred': (40, '有选区的冰底六成到八成是推测的'),
    'base_largely_inferred': (40, '整条轨迹的冰底有四成以上是推测的（按列数加权）'),
    'region_base_partly_inferred': (30, '有选区的冰底三成到六成是推测的'),
    'base_partly_inferred': (30, '整条轨迹的冰底有两成到四成是推测的（按列数加权）'),
    'long_inferred_stretch': (30, '冰底有连续 200 列以上是推测的'),
    'surface_discontinuities': (30, '地表追踪有超过 50 行的跳变（多数是数据空白列造成的）'),
    'no_ice_body_detected': (30, '没有找到冰体'),
    'no_ground_reference': (10, '两侧都没有地面可参照（整条轨迹都在冰上时属于正常情况）'),
    'ice_body_only_in_new_mask': (10, '旧 mask 没有选区，新算法找到了冰体'),
    'much_wider_than_previous_mask': (5, '新 mask 的列数超过旧 mask 的两倍（多数是旧 mask 只选了一窄条）'),
    'ice_body_reaches_track_end': (5, '冰体延伸到了轨迹的端点'),
}


def editable_regions(result, height):
    """Boundaries as control points for the editor (a few samples of vertical error), plus notes per region."""
    regions, notes = [], []
    for index, region in enumerate(result['regions'], 1):
        x = np.arange(region['x0'], region['x1'])
        top = np.clip(region['top'], 0, height - 1)
        bottom = np.clip(region['bottom'], 1, height)
        tolerance = min(2.0, max(0., (float(np.min(bottom - top)) - 1.) / 4.))
        while True:
            top_points, bottom_points = simplify_boundary(x, top, tolerance), simplify_boundary(x, bottom, tolerance)
            if max(len(top_points), len(bottom_points)) <= 2000 or tolerance > 8:
                break
            tolerance = max(tolerance, 1.) * 1.5
        ident = f'icebody-{index}'
        regions.append(dict(id=ident, x0=int(region['x0']), x1=int(region['x1']), top=top_points, bottom=bottom_points))
        above = region['base_above_ground_rows']
        notes.append(dict(
            id=ident, x0=int(region['x0']), x1=int(region['x1']),
            median_thickness_samples=int(np.median(bottom - top)),
            inferred_fraction=round(float(region['inferred_fraction']), 4),
            inferred_intervals=[[int(a + region['x0']), int(b + region['x0'])] for a, b in _runs(region['inferred'])],
            ground_reference=dict(left=bool(region['ground_reference']['left']), right=bool(region['ground_reference']['right'])),
            base_above_ground_rows=None if above is None else round(float(above), 1),
            touches_track_edge=bool(region['touches_track_edge']), contains_data_gap=bool(region['contains_data_gap']),
            boundary_tolerance_samples=float(tolerance)))
    return regions, notes


def review_flags(width, surface_jumps, notes, previous):
    """Flags of one track, in the order of FLAGS.

    `previous` holds the column ranges of the earlier mask, or None if there is none.
    A region's inferred share is the fraction of its columns with an inferred base;
    the track share weights the regions by their width.
    """
    found = set()
    new = np.zeros(width, bool)
    for note in notes:
        new[note['x0']:note['x1']] = True
    old = None
    if previous is not None:
        old = np.zeros(width, bool)
        for a, b in previous:
            old[a:b] = True
    if not notes:
        found.add('no_ice_body_but_previous_mask_had_one' if old is not None and old.any() else 'no_ice_body_detected')
    else:
        if any(note['contains_data_gap'] for note in notes):
            found.add('data_gap_inside_ice_body')
        columns = np.array([note['x1'] - note['x0'] for note in notes], float)
        inferred = np.array([note['inferred_fraction'] for note in notes])
        if inferred.max() > RULE['region_almost_all_inferred']:
            found.add('region_base_almost_all_inferred')
        elif inferred.max() > RULE['region_mostly_inferred']:
            found.add('region_base_mostly_inferred')
        elif inferred.max() > RULE['region_partly_inferred']:
            found.add('region_base_partly_inferred')
        share = (inferred * columns).sum() / columns.sum()
        if share > RULE['track_inferred_share']:
            found.add('base_largely_inferred')
        elif share > RULE['track_partly_inferred_share']:
            found.add('base_partly_inferred')
        if max((b - a for note in notes for a, b in note['inferred_intervals']), default=0) >= RULE['inferred_stretch_columns']:
            found.add('long_inferred_stretch')
        if old is not None:
            if not old.any():
                found.add('ice_body_only_in_new_mask')
            elif (old & new).sum() < RULE['covers_previous'] * old.sum():
                found.add('covers_less_than_half_of_previous_mask')
            elif new.sum() < RULE['narrower_than_previous'] * old.sum():
                found.add('narrower_than_previous_mask')
            elif new.sum() > RULE['wider_than_previous'] * old.sum():
                found.add('much_wider_than_previous_mask')
        if any(not note['ground_reference']['left'] and not note['ground_reference']['right'] for note in notes):
            found.add('no_ground_reference')
        if any(note['touches_track_edge'] for note in notes):
            found.add('ice_body_reaches_track_end')
    if surface_jumps:
        found.add('surface_discontinuities')
    return [flag for flag in FLAGS if flag in found]


def stored_shape(path, name):
    """Array shape read from the NPZ header, without decompressing the array."""
    with zipfile.ZipFile(path) as archive, archive.open(name + '.npy') as handle:
        version = np.lib.format.read_magic(handle)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        return tuple(read(handle)[0])


def process_track(track, source, split, output_root, old_root):
    started = time.monotonic()
    folder = Path(output_root) / track
    folder.mkdir(parents=True, exist_ok=True)
    record = dict(track=track, source_split=split, status='failed', shape=None, proposal=None, export=None)
    try:
        if shutil.disk_usage(output_root).free < 8 * 1024 ** 3:
            raise OSError('Less than 8 GiB free; stopped writing large radar crops')
        raw, _ = read_rgram_img_from_lbl(source)
        height, width = raw.shape
        record['shape'] = [int(height), int(width)]
        result = propose_icebody(raw)
        regions, notes = editable_regions(result, height)
        old = preview.old_regions(old_root, track) if old_root is not None else []
        jumps = int(result['legacy'].get('surface_jumps_over_50_samples', 0))
        flags = review_flags(width, jumps, notes, None if old_root is None else [(r['x0'], r['x1']) for r in old])
        surface = result['surface']
        sampled = np.unique(np.round(np.linspace(0, width - 1, min(width, 512))).astype(int))
        y0 = max(0, int(np.percentile(surface, 1)) - 100)
        y1 = min(height, max([int(np.percentile(surface, 99)) + 400] + [int(r['bottom'].max()) + 120 for r in result['regions']]))
        detector = dict(
            name=DETECTOR, parameters=json.loads(json.dumps(PARAMS)), regions=notes,
            # Nothing is bridged in this mask. Columns with an inferred base are listed per region
            # (inferred_intervals), so bridge_mask stays empty.
            connection=dict(gap_intervals=[], candidate_count=len(regions)),
            surface_tracker='roi_editor.detection_core.propose, interpolated across columns without data',
            surface_reference_is_reviewed=False, ice_base_is_reviewed=False,
            assumption='ice base = deepest brightening interface with no layer-like structure beneath it; '
                       'wave speed in ice assumed constant (ice_index)',
            surface_jumps_over_50_samples=jumps)
        record['proposal'] = dict(regions=regions, surface=[[int(x), int(surface[x])] for x in sampled],
                                  view_bbox=[0, y0, int(width), y1], review_reasons=flags, detector=detector)
        if regions:
            regions = validate_regions(regions, raw.shape)
            record['proposal']['regions'] = regions
            record['export'] = export_annotation(
                raw, track, split, source, regions, output_root, detector=detector, reviewed=False,
                annotation_status='automatic_unreviewed',
                notes='Automatic ice-body mask: surface + 5 samples down to the ice base, ice columns only. Unreviewed.')
            record['status'] = 'automatic'
        else:
            record['status'] = 'no_candidate'
        # pictures show the exported (simplified) boundaries
        shown = []
        for region, dense in zip(regions, result['regions']):
            top, bottom = raster_boundaries(region)
            shown.append(dict(x0=region['x0'], x1=region['x1'], top=top, bottom=bottom, inferred=dense['inferred']))
        sheet = preview.review_sheet(None, raw, result['floor'], surface, old, shown, track, split)
        sheet.save(folder / 'overview.jpg', quality=88)
        preview.new_mask_panel(raw, result['floor'], surface, shown).resize((935, 327), Image.Resampling.LANCZOS).save(
            folder / 'thumb.jpg', quality=85)
    except Exception as error:
        record['status'] = 'failed'
        record['error'] = str(error)
        record['traceback'] = traceback.format_exc()
        for name in ('overview.jpg', 'thumb.jpg'):
            Image.new('RGB', (935, 327), '#26332e').save(folder / name, quality=85)
    record['processing_seconds'] = round(time.monotonic() - started, 3)
    record['completed_at'] = now()
    write_json(folder / 'result.json', record)
    return record


def flag_legend():
    """Flag meanings and the listing threshold, for the gallery."""
    return dict(flag_meanings={flag: text for flag, (_, text) in FLAGS.items()}, attention_listed_from=LISTED_FROM)


def manifest_item(record):
    """Summary row. The gap fields keep the names the gallery reads; here they count inferred-base columns."""
    proposal = record.get('proposal') or {}
    notes = proposal.get('detector', {}).get('regions', [])
    inferred = [b - a for note in notes for a, b in note['inferred_intervals']]
    track = record['track']
    flags = list(proposal.get('review_reasons', []))
    if record['status'] == 'failed':
        flags.insert(0, 'processing_failed')
    return dict(track=track, split=record['source_split'], status=record['status'],
                candidate_count=len(notes), connected_gap_columns=int(sum(inferred)),
                largest_gap_columns=int(max(inferred, default=0)), flags=flags,
                attention=int(sum(FLAGS[flag][0] for flag in flags)),
                thumbnail_url=f'/api/batch-image?track={track}&kind=thumb',
                preview_url=f'/api/batch-image?track={track}&kind=preview',
                editor_url=f'/?track={track}', error=record.get('error'),
                processing_seconds=record.get('processing_seconds'))


def run(args):
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'removed_tracks.json').exists():
        raise ValueError('Tracks were removed from this batch (prune); process tracks into a new --out instead')
    sources = catalog(args.data_root, args.split)
    selected = args.tracks or sorted(sources)
    if len(set(selected)) != len(selected) or any(track not in sources for track in selected):
        raise ValueError('Unknown or duplicate track identifiers')
    module = Path(__file__).parent
    hashes = {name: hashlib.sha256((module / name).read_bytes()).hexdigest() for name in CODE_FILES}
    config = dict(detector=DETECTOR, algorithm_sha256=hashes, parameters=json.loads(json.dumps(PARAMS)),
                  context_padding=32, background_weight=.1, source_root=str(args.data_root.resolve()),
                  split_path=str(args.split.resolve()), annotation_status='automatic_unreviewed',
                  previous_batch=None if args.old_batch is None else str(args.old_batch.resolve()))
    config_file = output / 'run_config.json'
    if config_file.exists():
        if not args.resume:
            raise FileExistsError('Batch already exists; pass --resume or choose a new --out')
        if json.loads(config_file.read_text(encoding='utf-8')) != config:
            raise ValueError('Existing batch algorithm/config differs; choose a new output directory')
    else:
        if any(output.iterdir()):
            raise FileExistsError('Use a new empty output directory')
        write_json(config_file, config)
        snapshot = output / 'source_snapshot'
        snapshot.mkdir()
        for name in CODE_FILES + ('icebody_preview.py',):
            shutil.copy2(module / name, snapshot / name)
    results = {}
    if args.resume:
        for track in selected:
            path = output / track / 'result.json'
            if path.exists():
                record = json.loads(path.read_text(encoding='utf-8'))
                if record['status'] == 'failed' and args.retry_failed:
                    continue
                if record.get('export'):
                    base = output / track / record['export']['version']
                    if not all((base / name).is_file() for name in record['export']['files']):
                        continue
                if (output / track / 'overview.jpg').exists() and (output / track / 'thumb.jpg').exists():
                    results[track] = record
    pending = [track for track in selected if track not in results]
    started = time.monotonic()

    def publish(status):
        items = [manifest_item(results[t]) for t in selected if t in results]
        counts = {k: sum(i['status'] == k for i in items) for k in ('automatic', 'no_candidate', 'failed')}
        summary = dict(batch_id=output.name, mask_kind='icebody', detector=DETECTOR, status=status, total=len(selected),
                       processed=len(items), counts=counts, updated_at=now(), output_root=str(output), items=items,
                       annotation_status='automatic_unreviewed', source_pixels_modified=False,
                       gap_fields_mean='columns whose ice base is inferred', **flag_legend(),
                       completed_this_run=len(results) - (len(selected) - len(pending)),
                       elapsed_seconds=round(time.monotonic() - started, 1))
        write_json(output / 'batch_summary.json', summary)
        return summary

    publish('running')
    print(f'Batch {output.name}: {len(selected)} tracks, {len(pending)} pending, workers={args.workers}', flush=True)
    last = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_track, t, *sources[t], output, args.old_batch): t for t in pending}
            for future in as_completed(futures):
                track = futures[future]
                record = future.result()
                results[track] = record
                if len(results) % 50 == 0 or time.monotonic() - last > 30 or len(results) == len(selected):
                    summary = publish('running')
                    last = time.monotonic()
                    print(f'{len(results)}/{len(selected)} {summary["counts"]} last={track} '
                          f'{record["processing_seconds"]}s elapsed={summary["elapsed_seconds"]}s', flush=True)
    except BaseException:
        publish('interrupted')
        raise
    summary = publish('complete')
    print(json.dumps({k: v for k, v in summary.items() if k != 'items'}, ensure_ascii=False), flush=True)
    return summary


def removed_tracks(root):
    """Tracks removed by `prune`, as {track: record}; empty if the batch was never pruned."""
    path = Path(root) / 'removed_tracks.json'
    if not path.exists():
        return {}
    return {row['track']: row for row in json.loads(path.read_text(encoding='utf-8'))['tracks']}


def write_unless_same(path, value, ignore=('generated_at',)):
    """Write JSON unless only the time stamp would change; True when written.

    The training manifest stores the SHA256 of training_candidates.json, so checking a
    batch again must not rewrite an unchanged file.
    """
    path = Path(path)
    value = json.loads(json.dumps(value, allow_nan=False))
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding='utf-8'))
        except ValueError:
            existing = None
        if isinstance(existing, dict) and ({k: v for k, v in existing.items() if k not in ignore}
                                           == {k: v for k, v in value.items() if k not in ignore}):
            return False
    write_json(path, value)
    return True


def coverage_errors(kept, removed, sources, total):
    """Every source track has to be either kept or removed, exactly once."""
    errors = []
    if len(set(kept)) != len(kept) or len(kept) != total:
        errors.append('The summary lists a track twice or its total is wrong')
    if set(kept) & set(removed):
        errors.append('A track is both kept and removed')
    if set(kept) | set(removed) != set(sources):
        errors.append('Kept and removed tracks together do not cover every source track exactly once')
    return [dict(track=None, error=text) for text in errors]


def verify(root):
    """Check every export against its boundaries, then write the training candidates."""
    root = Path(root).resolve()
    summary = json.loads((root / 'batch_summary.json').read_text(encoding='utf-8'))
    if summary['status'] != 'complete':
        raise ValueError('Batch is not complete yet')
    config = json.loads((root / 'run_config.json').read_text(encoding='utf-8'))
    sources = catalog(config['source_root'], config['split_path'])
    failures, entries = [], []
    counts, roi_pixels, exported_bytes = Counter(), 0, 0
    for index, item in enumerate(summary['items'], 1):
        track = item['track']
        try:
            folder = root / track
            record = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
            source, split = sources[track]
            if record['track'] != track or record['status'] != item['status'] or record['source_split'] != split:
                raise AssertionError('Summary and result disagree')
            for name in ('overview.jpg', 'thumb.jpg'):
                with Image.open(folder / name) as image:
                    image.verify()
            if record['status'] == 'failed':
                raise AssertionError(record.get('error', 'Processing failed'))
            info = parse_rgram_lbl(source)
            if record['shape'] != [info['lines'], info['samples']]:
                raise AssertionError('Shape differs from the source label')
            notes = record['proposal']['detector']['regions']
            if record['status'] == 'no_candidate':
                if record['proposal']['regions'] or record['export'] is not None:
                    raise AssertionError('Track without ice body has an export')
            else:
                exported = record['export']
                target = folder / exported['version']
                if not all((target / name).is_file() for name in exported['files']):
                    raise AssertionError('Exported files are missing')
                exported_bytes += sum((target / name).stat().st_size for name in exported['files'])
                annotation = json.loads((target / 'annotation.json').read_text(encoding='utf-8'))
                if (annotation['track'] != track or annotation['source_split'] != split or annotation['reviewed'] is not False
                        or annotation['annotation_status'] != 'automatic_unreviewed' or annotation['source_pixels_modified']):
                    raise AssertionError('Annotation identity or status is wrong')
                regions = validate_regions(annotation['regions'], record['shape'])
                if regions != record['proposal']['regions'] or len(regions) != len(notes):
                    raise AssertionError('Annotation regions differ from the proposal')
                by_region = {entry['region_id']: entry for entry in annotation['exports']}
                for region in regions:
                    name = by_region[region['id']]['file']
                    with np.load(target / name, allow_pickle=False) as z:
                        if str(z['source_track']) != track or str(z['source_split']) != split or bool(z['reviewed']):
                            raise AssertionError('NPZ identity is wrong')
                        x0, y0, x1, y1 = map(int, z['bbox_xyxy_exclusive'])
                        top, bottom = raster_boundaries(region)
                        np.testing.assert_array_equal(top, z['top_row_original'])
                        np.testing.assert_array_equal(bottom, z['bottom_row_original'])
                        expected = np.zeros((y1 - y0, x1 - x0), bool)
                        rows_index = np.arange(y0, y1)[:, None]
                        expected[:, region['x0'] - x0:region['x1'] - x0] = (rows_index >= top) & (rows_index < bottom)
                        np.testing.assert_array_equal(z['annotation_mask'], expected)
                        roi = expected & z['valid_mask']
                        np.testing.assert_array_equal(z['roi_mask'], roi)
                        if (z['bridge_mask'].any() or not roi.any()
                                or stored_shape(target / name, 'input_raw') != expected.shape):
                            raise AssertionError('Unexpected bridge mask, empty ROI or crop shape')
                        roi_pixels += int(roi.sum())
                        entries.append(dict(track=track, source_split=split, region_id=region['id'],
                                            npz_path=f"{track}/{exported['version']}/{name}",
                                            annotation_path=f"{track}/{exported['version']}/annotation.json",
                                            shape=[y1 - y0, x1 - x0], annotation_status='automatic_unreviewed',
                                            roi_pixels=int(roi.sum()), bridge_pixels=0))
            counts[record['status']] += 1
        except Exception as error:
            failures.append(dict(track=track, error=str(error)))
        if index % 500 == 0:
            print(f'Checked {index}/{len(summary["items"])}; failures={len(failures)}', flush=True)
    removed = removed_tracks(root)
    failures += coverage_errors([item['track'] for item in summary['items']], removed, sources, summary['total'])
    failures += [dict(track=track, error='Removed track still has a folder') for track in sorted(removed) if (root / track).exists()]
    report = dict(status='passed_numerical_consistency_only' if not failures else 'failed', checked_at=now(),
                  total_tracks=len(summary['items']), removed_tracks=len(removed), counts=dict(counts),
                  regions=len(entries), failures=failures,
                  roi_pixels=roi_pixels, exported_bytes=exported_bytes, detection_accuracy_evaluated=False)
    write_json(root / 'verification.json', report)
    if not failures:
        write_unless_same(root / 'training_candidates.json', dict(
            schema='radar_roi_training_candidates_v1', data_root=str(root), generated_at=now(), detector=DETECTOR,
            counts_by_split=dict(Counter(entry['source_split'] for entry in entries)),
            tracks_by_split=dict(Counter(split for split in {e['track']: e['source_split'] for e in entries}.values())),
            current_loader_drop_in_compatible=False, ground_truth_available=False,
            official_training_data_modified=False, entries=entries))
    print(json.dumps(dict(status=report['status'], counts=report['counts'], regions=report['regions'],
                          failures=len(failures), exported_gb=round(exported_bytes / 1e9, 2)), ensure_ascii=False), flush=True)
    return not failures


def attention(root):
    """Recompute the flags of every track and write the list, most pressing first.

    Uses only what the run stored (shape, regions, surface jumps) and the column ranges of
    the earlier mask, so the rules can change without recomputing any mask. The flags go to
    result.json (editor) and batch_summary.json (gallery).
    """
    root = Path(root).resolve()
    summary = json.loads((root / 'batch_summary.json').read_text(encoding='utf-8'))
    if summary['status'] != 'complete':
        raise ValueError('Batch is not complete yet')
    old_root = json.loads((root / 'run_config.json').read_text(encoding='utf-8'))['previous_batch']
    items, rows, rewritten = [], [], 0
    for item in summary['items']:
        path = root / item['track'] / 'result.json'
        record = json.loads(path.read_text(encoding='utf-8'))
        proposal = record.get('proposal')
        if record['status'] != 'failed' and proposal:
            previous = None if old_root is None else [(r['x0'], r['x1']) for r in preview.old_regions(old_root, item['track'])]
            flags = review_flags(record['shape'][1], proposal['detector']['surface_jumps_over_50_samples'],
                                 proposal['detector']['regions'], previous)
            if flags != proposal['review_reasons']:
                proposal['review_reasons'] = flags
                write_json(path, record)
                rewritten += 1
        entry = manifest_item(record)
        items.append(entry)
        rows.append(dict(track=entry['track'], split=entry['split'], status=entry['status'], attention=entry['attention'],
                         flags=entry['flags'], regions=(proposal or {}).get('detector', {}).get('regions', [])))
    summary.update(items=items, flags_updated_at=now(), **flag_legend())
    write_json(root / 'batch_summary.json', summary)
    rows.sort(key=lambda row: (-row['attention'], row['track']))
    write_json(root / 'attention.json', dict(
        generated_at=now(), listed_from_weight=LISTED_FROM, likely_wrong_from_weight=LIKELY_WRONG, rule=RULE,
        flags={flag: dict(weight=weight, meaning=text) for flag, (weight, text) in FLAGS.items()}, tracks=rows))
    status = Counter(row['status'] for row in rows)
    flag_counts = Counter(flag for row in rows for flag in row['flags'])
    first = [row for row in rows if row['attention'] >= LIKELY_WRONG]
    second = [row for row in rows if LISTED_FROM <= row['attention'] < LIKELY_WRONG]
    lines = ['# 冰体 mask 批量结果：需要留意的轨迹', '',
             f"共 {len(rows)} 条轨迹：{status.get('automatic', 0)} 条有冰体（{sum(len(row['regions']) for row in rows)} 个选区），"
             f"{status.get('no_candidate', 0)} 条没有找到冰体，{status.get('failed', 0)} 条处理失败。", '',
             f'列入清单的有 {len(first) + len(second)} 条：第一档 {len(first)} 条（很可能有问题），第二档 {len(second)} 条（值得看一眼）；'
             f'其余 {len(rows) - len(first) - len(second)} 条没有列入。', '',
             '清单是按规则自动列出的，不是逐条人工确认的结果：列入不代表一定有错，没列入也不代表一定正确。', '',
             '每条轨迹的图是该轨迹文件夹里的 `overview.jpg`，上面是旧 mask，下面是新 mask；'
             '绿线是看得见界面的冰底，品红线是推测的冰底。', '',
             '## 各类标记的数量', '',
             f'一条轨迹可以同时有几个标记，权重相加：合计不低于 {LIKELY_WRONG} 进第一档，不低于 {LISTED_FROM} 进第二档。', '',
             '| 标记 | 轨迹数 | 权重 |', '|---|---:|---:|']
    lines += [f'| {text} | {flag_counts.get(flag, 0)} | {weight} |' for flag, (weight, text) in FLAGS.items()]
    for title, group in ((f'第一档：很可能有问题（{len(first)} 条）', first), (f'第二档：值得看一眼（{len(second)} 条）', second)):
        lines += ['', f'## {title}', '', '| 轨迹 | 划分 | 权重 | 选区数 | 各选区冰底推测的比例 | 原因 |', '|---|---|---:|---:|---|---|']
        for row in group:
            share = '、'.join(f"{note['inferred_fraction']:.0%}" for note in row['regions']) or '—'
            reasons = '；'.join(FLAGS[flag][1].split('（')[0] for flag in row['flags'])   # the table above has the full text
            lines.append(f"| {row['track']} | {row['split']} | {row['attention']} | {len(row['regions'])} | {share} | {reasons} |")
    (root / 'attention.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(tracks=len(rows), likely_wrong=len(first), worth_a_look=len(second), results_rewritten=rewritten,
                          flags={flag: flag_counts.get(flag, 0) for flag in FLAGS}), ensure_ascii=False), flush=True)
    return first, second


def prune(root, exclusions=None):
    """Remove every listed track from a complete batch, plus the tracks named in `exclusions`.

    `exclusions` is a JSON file {track: reason} for tracks rejected by eye. The record
    (removed_tracks.json / .md) is written before any folder is deleted, so an interrupted
    run can simply be repeated. Only this batch's own output is deleted. Run `verify` afterwards.
    """
    root = Path(root).resolve()
    summary = json.loads((root / 'batch_summary.json').read_text(encoding='utf-8'))
    if summary['status'] != 'complete':
        raise ValueError('Batch is not complete yet')
    by_eye = {} if exclusions is None else json.loads(Path(exclusions).read_text(encoding='utf-8'))
    earlier = removed_tracks(root)
    unknown = sorted(set(by_eye) - {item['track'] for item in summary['items']} - set(earlier))
    if unknown:
        raise ValueError(f'Excluded tracks are not in this batch: {unknown[:5]}')
    kept, removed = [], dict(earlier)
    for item in summary['items']:
        track = item['track']
        if not re.fullmatch(r'S_\d{8}', track):
            raise ValueError(f'Unexpected track name: {track}')
        if track in removed:
            continue                                                # left over from an interrupted run
        if item['attention'] < LISTED_FROM and track not in by_eye:
            kept.append(item)
            continue
        record = json.loads((root / track / 'result.json').read_text(encoding='utf-8'))
        notes = (record.get('proposal') or {}).get('detector', {}).get('regions', [])
        removed[track] = dict(track=track, split=item['split'], status=item['status'], attention=item['attention'],
                              flags=item['flags'], seen_by_eye=by_eye.get(track),
                              regions=[dict(x0=n['x0'], x1=n['x1'], inferred_fraction=n['inferred_fraction']) for n in notes],
                              removed_at=now())
    rows = sorted(removed.values(), key=lambda row: (-row['attention'], row['track']))
    original = summary.get('original_total', summary['total'])
    write_json(root / 'removed_tracks.json', dict(
        batch_id=summary['batch_id'], generated_at=now(), original_total=original, kept=len(kept), removed=len(rows),
        listed_from_weight=LISTED_FROM, rule=RULE, flags={flag: dict(weight=w, meaning=t) for flag, (w, t) in FLAGS.items()},
        tracks=rows))
    flag_counts = Counter(flag for row in rows for flag in row['flags'])
    lines = ['# 冰体 mask 批次：已剔除的轨迹', '',
             f'原有 {original} 条轨迹，剔除 {len(rows)} 条，留下 {len(kept)} 条。', '',
             '剔除的是按规则判断“可能有问题”的轨迹，加上人工看图时发现有问题的轨迹。规则是保守的：被剔除的轨迹里有相当一部分其实没有问题。',
             '被剔除轨迹的 mask、裁剪数据和预览图都已从本批次目录删除；原始雷达数据和旧 mask 没有动。', '',
             '## 各种原因的条数', '', '一条轨迹可以同时有几个原因。', '', '| 原因 | 轨迹数 |', '|---|---:|']
    lines += [f'| {text} | {flag_counts[flag]} |' for flag, (weight, text) in FLAGS.items()
              if flag_counts.get(flag) and weight >= LISTED_FROM]
    lines += [f"| 人工看图时发现有问题 | {sum(bool(row['seen_by_eye']) for row in rows)} |", '',
              '## 清单', '', '| 轨迹 | 划分 | 各选区冰底推测的比例 | 原因 |', '|---|---|---|---|']
    for row in rows:
        share = '、'.join(f"{region['inferred_fraction']:.0%}" for region in row['regions']) or '—'
        reasons = [FLAGS[flag][1].split('（')[0] for flag in row['flags'] if FLAGS[flag][0] >= LISTED_FROM]
        if row['seen_by_eye']:
            reasons.insert(0, f"人工看图：{row['seen_by_eye']}")
        lines.append(f"| {row['track']} | {row['split']} | {share} | {'；'.join(reasons)} |")
    (root / 'removed_tracks.md').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    for row in rows:                                                # the record is on disk, now delete
        folder = root / row['track']
        if folder.parent != root:
            raise ValueError(f'Refusing to delete outside the batch: {folder}')
        if folder.exists():
            shutil.rmtree(folder)
    summary.update(items=kept, total=len(kept), processed=len(kept), original_total=original, removed_count=len(rows),
                   counts={k: sum(item['status'] == k for item in kept) for k in ('automatic', 'no_candidate', 'failed')},
                   updated_at=now(), **flag_legend())
    write_json(root / 'batch_summary.json', summary)
    for name in ('attention.md', 'attention.json', 'verification.json', 'training_candidates.json'):
        (root / name).unlink(missing_ok=True)                       # they describe the batch before pruning
    print(json.dumps(dict(original=original, kept=len(kept), removed=len(rows),
                          removed_by_eye=sum(bool(row['seen_by_eye']) for row in rows),
                          kept_by_split=dict(Counter(item['split'] for item in kept))), ensure_ascii=False), flush=True)
    return kept, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    runner = commands.add_parser('run', help='process tracks')
    runner.add_argument('--data-root', type=Path, default=ROOT / 'rgram')
    runner.add_argument('--split', type=Path, default=ROOT / 'runs/sharad_v2_20260924_160/split.json')
    runner.add_argument('--out', type=Path, default=DEFAULT_OUTPUT)
    runner.add_argument('--old-batch', type=Path, default=DEFAULT_OLD,
                        help='earlier batch shown for comparison in overview.jpg')
    runner.add_argument('--tracks', nargs='+')
    runner.add_argument('--workers', type=int, default=1)
    runner.add_argument('--resume', action='store_true')
    runner.add_argument('--retry-failed', action='store_true')
    checker = commands.add_parser('verify', help='check every export of a complete batch')
    checker.add_argument('--batch-root', type=Path, default=DEFAULT_OUTPUT)
    lister = commands.add_parser('attention', help='list the tracks that deserve a look')
    lister.add_argument('--batch-root', type=Path, default=DEFAULT_OUTPUT)
    pruner = commands.add_parser('prune', help='delete the listed tracks from the batch (run attention first, verify after)')
    pruner.add_argument('--batch-root', type=Path, required=True)
    pruner.add_argument('--exclusions', type=Path, help='JSON {track: reason} of tracks that looked wrong by eye')
    args = parser.parse_args(argv)
    if args.command == 'run':
        if not 1 <= args.workers <= 8:
            parser.error('--workers must be in 1..8')
        run(args)
    elif args.command == 'verify':
        raise SystemExit(0 if verify(args.batch_root) else 1)
    elif args.command == 'attention':
        attention(args.batch_root)
    else:
        prune(args.batch_root, args.exclusions)


if __name__ == '__main__':
    main()
