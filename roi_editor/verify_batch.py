"""Consistency checks for every finished connected-ROI export (read-only).

Checks geometry and file integrity, not whether the detection itself is right.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image

from data_process import parse_rgram_lbl
from roi_editor.batch import DEFAULT_OUTPUT, ROOT, catalog, now, write_json
from roi_editor.export import raster_boundaries, validate_regions


def verify(root, report_path):
    root = Path(root)
    summary = json.loads((root/'batch_summary.json').read_text(encoding='utf-8'))
    assert summary['status'] == 'complete', 'Batch is not complete yet'
    sources = catalog(ROOT/'rgram', ROOT/'runs/sharad_v2_20260924_160/split.json')
    ids = [item['track'] for item in summary['items']]
    assert len(ids) == summary['processed'] == summary['total'] == len(set(ids))
    assert set(ids) == set(sources), 'Final batch does not cover all source tracks'
    failures = []
    counts = Counter()
    total_roi = 0
    total_bridge = 0
    total_bytes = 0
    training_entries = []
    for index, item in enumerate(summary['items'], 1):
        track = item['track']
        try:
            folder = root/track
            record = json.loads((folder/'result.json').read_text(encoding='utf-8'))
            assert record['track'] == track and record['status'] == item['status']
            source, split = sources[track]
            assert record['source_split'] == item['split'] == split
            for name in ('overview.jpg', 'thumb.jpg'):
                with Image.open(folder/name) as image:
                    image.verify()
            if record['status'] == 'failed':
                raise AssertionError(record.get('error', 'Processing failed'))
            info = parse_rgram_lbl(source)
            assert record['shape'] == [info['lines'], info['samples']]
            if record['status'] == 'no_candidate':
                assert record['proposal']['regions'] == [] and record['export'] is None
            else:
                exported = record['export']
                target = folder/exported['version']
                assert all((target/name).is_file() for name in exported['files'])
                total_bytes += sum((target/name).stat().st_size for name in exported['files'])
                annotation = json.loads((target/'annotation.json').read_text(encoding='utf-8'))
                assert annotation['track'] == track and annotation['source_split'] == split
                assert annotation['reviewed'] is False and annotation['annotation_status'] == 'automatic_unreviewed'
                assert not annotation['source_pixels_modified'] and not annotation['resampled']
                regions = validate_regions(annotation['regions'], record['shape'])
                assert len(regions) == 1 and regions == record['proposal']['regions']
                region = regions[0]
                conn = annotation['detector']['connection']
                support = conn['observed_support_intervals']
                assert region['x0'] == min(a for a, b in support)
                assert region['x1'] == max(b for a, b in support)
                with np.load(target/'region_001.npz', allow_pickle=False) as z:
                    assert str(z['source_track']) == track and str(z['source_split']) == split
                    assert not bool(z['reviewed']) and str(z['annotation_status']) == 'automatic_unreviewed'
                    x0, y0, x1, y1 = map(int, z['bbox_xyxy_exclusive'])
                    shape = (y1-y0, x1-x0)
                    masks = {name: z[name] for name in ('annotation_mask', 'valid_mask', 'roi_mask', 'bridge_mask')}
                    assert all(a.shape == shape and a.dtype == bool for a in masks.values())
                    tt, bb = raster_boundaries(region)
                    np.testing.assert_array_equal(tt, z['top_row_original'])
                    np.testing.assert_array_equal(bb, z['bottom_row_original'])
                    expected = np.zeros(shape, dtype=bool)
                    yy = np.arange(y0, y1)[:, None]
                    expected[:, region['x0']-x0:region['x1']-x0] = (yy >= tt) & (yy < bb)
                    np.testing.assert_array_equal(masks['annotation_mask'], expected)
                    roi = expected & masks['valid_mask']
                    np.testing.assert_array_equal(masks['roi_mask'], roi)
                    gap = np.zeros(x1-x0, bool)
                    for a, b in conn['gap_intervals']:
                        gap[max(a, x0)-x0:min(b, x1)-x0] = True
                    np.testing.assert_array_equal(masks['bridge_mask'], roi & gap[None, :])
                    weight = np.where(masks['valid_mask'], np.where(roi, 1., annotation['background_weight']), 0.).astype(np.float32)
                    np.testing.assert_array_equal(z['loss_weight'], weight)
                    assert roi.any()
                    total_roi += int(roi.sum())
                    total_bridge += int(masks['bridge_mask'].sum())
                    training_entries.append(dict(track=track, source_split=split,
                        npz_path=f"{track}/{exported['version']}/region_001.npz",
                        annotation_path=f"{track}/{exported['version']}/annotation.json",
                        shape=list(shape), annotation_status='automatic_unreviewed',
                        roi_pixels=int(roi.sum()), bridge_pixels=int(masks['bridge_mask'].sum())))
            counts[record['status']] += 1
        except Exception as error:
            failures.append(dict(track=track, error=str(error)))
        if index % 400 == 0:
            print(f'Checked {index}/{len(ids)}; failures={len(failures)}', flush=True)
    for key, value in summary['counts'].items():
        assert sum(item['status'] == key for item in summary['items']) == value
    report = dict(status='passed_numerical_consistency_only' if not failures else 'failed',
        checked_at=now(), total_tracks=len(ids), counts=dict(counts), failures=failures,
        roi_pixels=total_roi, bridge_pixels=total_bridge, exported_bytes=total_bytes,
        full_source_coverage=True, detection_accuracy_evaluated=False,
        original_pixel_sample_audit=str(ROOT/'outputs/roi_connected_batch_qa/sample_audit.json'))
    write_json(report_path, report)
    if not failures:
        write_json(root/'training_candidates.json', dict(schema='radar_roi_training_candidates_v1',
            data_root=str(root.resolve()), generated_at=now(),
            counts_by_split=dict(Counter(item['source_split'] for item in training_entries)),
            current_loader_drop_in_compatible=False, ground_truth_available=False,
            official_training_data_modified=False, entries=training_entries))
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return not failures


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--report', type=Path, default=ROOT/'outputs/roi_connected_batch_qa/full_verification.json')
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    raise SystemExit(0 if verify(args.batch_root, args.report) else 1)
