"""Automatic exports have to stay distinguishable from manual annotations."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from roi_editor.export import export_annotation


class AutomaticExportTests(unittest.TestCase):
    def test_automatic_observations_and_bridged_gaps_remain_identifiable(self):
        raw = np.arange(80, dtype=np.float32).reshape(8, 10)-40
        raw[3, 4] = np.nan
        region = dict(id='connected', x0=2, x1=8, top=[[2, 1.2], [7, 1.2]], bottom=[[2, 6], [7, 6]])
        with tempfile.TemporaryDirectory() as tmp:
            result = export_annotation(raw, 'S_00000001', 'val', 'synthetic.lbl', [region], tmp,
                reviewed=False, annotation_status='automatic_unreviewed',
                detector={'connection': {'gap_intervals': [[4, 6]]}})
            folder = Path(result['output_dir'])
            meta = json.loads((folder/'annotation.json').read_text(encoding='utf-8'))
            self.assertFalse(meta['reviewed'])
            self.assertEqual(meta['annotation_status'], 'automatic_unreviewed')
            self.assertFalse(meta['ground_truth_available'])
            with np.load(folder/'region_001.npz', allow_pickle=False) as z:
                np.testing.assert_array_equal(z['input_raw'], raw)
                self.assertFalse(bool(z['reviewed']))
                self.assertEqual(str(z['source_split']), 'val')
                self.assertEqual(str(z['annotation_status']), 'automatic_unreviewed')
                expected = np.zeros(raw.shape, bool)
                expected[2:6, 4:6] = True
                expected &= np.isfinite(raw)
                np.testing.assert_array_equal(z['bridge_mask'], expected)
                self.assertFalse(np.any(z['bridge_mask'] & ~z['roi_mask']))
                self.assertTrue(np.any(z['roi_mask'] & ~z['bridge_mask']))

    def test_automatic_mode_cannot_claim_human_review(self):
        raw = np.ones((8, 10), np.float32)
        region = dict(id='a', x0=2, x1=8, top=[[2, 1], [7, 1]], bottom=[[2, 6], [7, 6]])
        with tempfile.TemporaryDirectory() as tmp:
            for settings in ({'reviewed': True, 'annotation_status': 'automatic_unreviewed'},
                             {'reviewed': False}, {'reviewed': False, 'annotation_status': 'unknown'}):
                with self.subTest(settings=settings), self.assertRaises(ValueError):
                    export_annotation(raw, 'S_00000001', 'test', 'synthetic.lbl', [region], tmp, **settings)
            self.assertFalse(list(Path(tmp).rglob('*.npz')))


if __name__ == '__main__':
    unittest.main()
