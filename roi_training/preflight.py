"""Read-only ROI input integrity audit before a long training run.

Checks every selected record in every split, using fixed depth/horizontal
anchors and measured bottom-band noise. This never fits normalization, evaluates
a model, changes splits, excludes tracks, or modifies source observations.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch

from experiment_utils import atomic_json, sha256_file
from roi_training.dataset import ROIPatchDataset
from roi_training.prepare import load_manifest


def audit(manifest_path, out_path, patch_h=176, patch_w=256, noise_scale=5., val_columns=3):
    manifest_path, out_path = Path(manifest_path), Path(out_path)
    manifest = load_manifest(manifest_path, verify_files=True)
    started = time.monotonic()
    rows, issues = [], []
    totals = Counter()
    split_counts = Counter()
    report = dict(schema='radar_roi_input_preflight_v1', status='running',
                  manifest_path=str(manifest_path.resolve()), manifest_sha256=sha256_file(manifest_path),
                  patch_shape=[patch_h, patch_w], noise_scale=noise_scale,
                  val_columns=val_columns, source_fingerprints_verified=True,
                  fitted_statistics=False, model_evaluation=False, source_data_modified=False,
                  tracks_automatically_excluded=False, expected_records=len(manifest['records']))

    def publish(final=False):
        report.update(status=('failed' if issues else 'passed') if final else 'running',
                      checked_at=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=round(time.monotonic()-started, 2),
                      checked_records=len(rows), checked_tracks=len({r['track_id'] for r in rows}),
                      records_with_issues=sum(bool(r['issues']) for r in rows),
                      tracks_with_issues=len({r['track_id'] for r in rows if r['issues']}),
                      counts_by_split=dict(split_counts), totals=dict(totals), issues=issues, records=rows)
        atomic_json(out_path, report)

    for split in ('train', 'val', 'test'):
        if not any(r['split'] == split for r in manifest['records']):
            continue
        dataset = ROIPatchDataset(manifest_path, split=split, training=False, patch_h=patch_h,
                                  patch_w=patch_w, noise_scale=noise_scale, val_columns=val_columns,
                                  verify_files=False, cache_mb=128)
        for record_index, record in enumerate(dataset.records):
            row = dict(record_id=record['id'], track_id=record['track_id'], split=split,
                       issues=[], patches_checked=0, source_depth_pixels=[0,0,0],
                       supervised_depth_pixels=[0,0,0])
            try:
                data = dataset.load_record(record_index)
                row['source_roi_pixels'] = int(data['roi'].sum())
                row['source_depth_pixels'] = [int((data['depth_bin'] == k).sum()) for k in range(3)]
                row['background_valid_pixels'] = int(data['noise_valid'].sum())
                row['background_valid_fraction'] = float(data['noise_valid'].mean())
                totals['source_roi_pixels'] += row['source_roi_pixels']
                totals['background_valid_pixels'] += row['background_valid_pixels']
                observed_count = supervised_count = before_roi_count = after_roi_count = 0
                occupancies = []
                for local in range(3*val_columns):
                    index = record_index*3*val_columns+local
                    requested = local//val_columns
                    try:
                        item = dataset[index]
                        roi, valid, weight = item['roi_mask'], item['valid_mask'], item['loss_weight']
                        if not torch.isfinite(item['noisy']).all() or not torch.isfinite(item['reflection']).all():
                            raise ValueError('Nonfinite network input/reference')
                        if not torch.isfinite(weight).all() or (weight < 0).any() or (weight[~valid] != 0).any():
                            raise ValueError('Invalid supervision weight')
                        if not roi.any() or not (weight[roi] > 0).any():
                            raise ValueError('No positive-weight ROI supervision')
                        if row['source_depth_pixels'][requested] and not ((item['depth_bin'] == requested) & roi).any():
                            raise ValueError('Requested available depth bin lost after noise/validity masking')
                        row['patches_checked'] += 1
                        totals['patches_checked'] += 1
                        observed_count += int(item['observation_valid_mask'].sum())
                        supervised_count += int(valid.sum())
                        after_roi_count += int(roi.sum())
                        x0,y0,x1,y1 = map(int,item['crop_xyxy_original'])
                        bx,by = map(int,data['bbox'][:2])
                        before_roi_count += int(data['roi'][y0-by:y1-by,x0-bx:x1-bx].sum())
                        occupancies.append(float(item['roi_fraction']))
                        for depth in range(3):
                            count = int(((item['depth_bin'] == depth) & roi).sum())
                            row['supervised_depth_pixels'][depth] += count
                            totals['supervised_depth_'+str(depth)+'_pixels'] += count
                    except Exception as error:
                        row['issues'].append(dict(stage='patch', requested_depth=requested,
                                                  horizontal_index=local%val_columns, error=str(error)))
                row.update(observed_patch_pixels=observed_count, supervised_patch_pixels=supervised_count,
                           supervised_valid_fraction=supervised_count/observed_count if observed_count else 0.,
                           supervised_roi_fraction=after_roi_count/before_roi_count if before_roi_count else 0.,
                           min_patch_roi_fraction=min(occupancies) if occupancies else None,
                           mean_patch_roi_fraction=float(np.mean(occupancies)) if occupancies else None,
                           available_depth_bins=sum(v>0 for v in row['source_depth_pixels']),
                           supervised_depth_bins=sum(v>0 for v in row['supervised_depth_pixels']))
                totals['observed_patch_pixels'] += observed_count
                totals['supervised_patch_pixels'] += supervised_count
                if row['available_depth_bins'] == row['supervised_depth_bins']:
                    totals['records_all_available_depth_bins_supervised'] += 1
            except Exception as error:
                row['issues'].append(dict(stage='record',error=str(error)))
            rows.append(row)
            split_counts[split] += 1
            issues.extend(dict(record_id=record['id'],track_id=record['track_id'],split=split,**issue)
                          for issue in row['issues'])
            if len(rows)%100 == 0 or len(rows) == len(manifest['records']):
                print(f"Preflight {len(rows)}/{len(manifest['records'])} records; "
                      f"patches={totals['patches_checked']}; issues={len(issues)}",flush=True)
                publish()
    if len(rows) != len(manifest['records']):
        issues.append(dict(stage='coverage',error='Not every manifest record was checked'))
    publish(final=True)
    print(f"Preflight {report['status']}: {len(rows)} records, {len(issues)} issues; {out_path}",flush=True)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True)
    p.add_argument('--out',default='outputs/roi_training_qa/preflight.json')
    p.add_argument('--patch_h',type=int,default=176)
    p.add_argument('--patch_w',type=int,default=256)
    p.add_argument('--noise_scale',type=float,default=5.)
    p.add_argument('--val_columns',type=int,default=3)
    args=p.parse_args(argv)
    torch.set_num_threads(2)
    result=audit(args.manifest,args.out,args.patch_h,args.patch_w,args.noise_scale,args.val_columns)
    return 0 if result['status']=='passed' else 1


if __name__=='__main__':
    raise SystemExit(main())
