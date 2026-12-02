import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from roi_training.preflight import audit


class TinyDataset:
    bad = False
    def __init__(self,*args,**kwargs):
        self.records=[dict(id='r1',track_id='S_00000001',split='train')]
    def load_record(self,index):
        return dict(roi=np.ones((3,2),bool),depth_bin=np.array([[0,0],[1,1],[2,2]]),
                    noise_valid=np.ones((3,2),bool),bbox=np.array([10,20,12,23]))
    def __getitem__(self,index):
        valid=torch.ones((1,3,2),dtype=torch.bool)
        noisy=torch.ones((1,3,2))
        if self.bad:
            noisy[0,0,0]=float('nan')
        return dict(noisy=noisy,reflection=torch.ones((1,3,2)),valid_mask=valid,
                    roi_mask=valid,loss_weight=torch.ones((1,3,2)),observation_valid_mask=valid,
                    depth_bin=torch.tensor([[[0,0],[1,1],[2,2]]]),
                    crop_xyxy_original=torch.tensor([10,20,12,23]),roi_fraction=1.)


class PreflightTests(unittest.TestCase):
    def run_audit(self,bad=False):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'report.json'
            manifest=dict(records=[dict(id='r1',track_id='S_00000001',split='train')])
            TinyDataset.bad=bad
            with patch('roi_training.preflight.load_manifest',return_value=manifest), \
                 patch('roi_training.preflight.sha256_file',return_value='fixture'), \
                 patch('roi_training.preflight.ROIPatchDataset',TinyDataset):
                report=audit(Path(folder)/'manifest.json',path)
            self.assertEqual(json.loads(path.read_text())['status'],report['status'])
            return report

    def test_all_records_and_depths_are_counted_without_changing_inputs(self):
        report=self.run_audit()
        self.assertEqual(report['status'],'passed')
        self.assertEqual(report['totals']['patches_checked'],9)
        self.assertEqual(report['totals']['records_all_available_depth_bins_supervised'],1)
        self.assertEqual(report['records'][0]['supervised_valid_fraction'],1.)
        self.assertFalse(report['source_data_modified'])
        self.assertFalse(report['tracks_automatically_excluded'])

    def test_bad_inputs_are_reported_and_not_silently_excluded(self):
        report=self.run_audit(True)
        self.assertEqual(report['status'],'failed')
        self.assertEqual(report['tracks_with_issues'],1)
        self.assertEqual(report['checked_records'],1)
        self.assertEqual(len(report['issues']),9)
        self.assertIn('Nonfinite',report['issues'][0]['error'])


if __name__=='__main__':
    unittest.main()
