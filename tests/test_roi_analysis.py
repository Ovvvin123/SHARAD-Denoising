import csv
from pathlib import Path
import tempfile
import unittest

import torch

from experiment_utils import atomic_json
from roi_training.analyze_curves import summarize_run


class CurveSummaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        atomic_json(self.root/'train_args.json', dict(epochs=3, alpha_min=.5, alpha_max=1.5, noise_scale=5.))
        self.rows = [dict(epoch=i+1, train_weighted_loss=a, train_selection_loss=a,
            val_weighted_loss=b, val_selection_loss=c, val_deep_loss=d,
            val_deep_identity_loss=.5, val_deep_mae=d+.025, val_deep_identity_mae=.525,
            train_optimizer_updates=8, train_amp_skipped_updates=0, epoch_seconds=2.)
            for i, (a, b, c, d) in enumerate([(.4,.45,.4,.45),(.2,.3,.2,.25),(.1,.2,.3,.35)])]
        self.write_rows()
        (self.root/'checkpoints').mkdir()
        torch.save(dict(pipeline='roi_training_v1', epoch=2, best_selection_loss=.2), self.root/'checkpoints/best_roi.pth')

    def write_rows(self):
        with (self.root/'train_log.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0])); writer.writeheader(); writer.writerows(self.rows)

    def test_best_uses_selection_loss_and_partial_has_no_false_completion(self):
        summary, rows = summarize_run(self.root)
        self.assertEqual(summary['status'], 'partial')
        self.assertEqual(summary['completed_epochs'], 3)
        self.assertEqual(summary['best']['epoch'], 2)
        self.assertTrue(summary['best_checkpoint']['matches_logged_best'])
        self.assertAlmostEqual(summary['best']['deep']['loss_reduction_percent_vs_identity'], 50.)
        self.assertAlmostEqual(summary['final_logged']['deep']['loss_reduction_percent_vs_identity'], 30.)
        self.assertIsNone(summary['best']['roi']['loss'])
        self.assertEqual(summary['optimization']['optimizer_updates'], 24)

    def test_complete_requires_marker_and_matching_checkpoint(self):
        atomic_json(self.root/'training_complete.json', dict(epochs=3))
        self.assertEqual(summarize_run(self.root)[0]['status'], 'complete')
        torch.save(dict(pipeline='roi_training_v1', epoch=3, best_selection_loss=.3), self.root/'checkpoints/best_roi.pth')
        self.assertEqual(summarize_run(self.root)[0]['status'], 'inconsistent_completion')

    def test_nonfinite_row_never_counts_as_completed_epoch(self):
        self.rows[-1]['val_selection_loss'] = 'nan'
        self.write_rows()
        atomic_json(self.root/'training_complete.json', dict(epochs=3))
        summary, rows = summarize_run(self.root)
        self.assertEqual(summary['completed_epochs'], 2)
        self.assertEqual(summary['missing_epochs'], [3])
        self.assertEqual(summary['status'], 'inconsistent_completion')
        self.assertEqual(len(summary['rejected_rows']), 1)

    def test_trailing_partial_row_and_duplicate_epochs(self):
        self.rows = self.rows[:2]; self.write_rows()
        with (self.root/'train_log.csv').open('a', encoding='utf-8') as f:
            f.write('3,0.1,')
        summary, rows = summarize_run(self.root)
        self.assertEqual(summary['completed_epochs'], 2)
        self.assertEqual(summary['status'], 'partial')
        self.rows.append(self.rows[-1]); self.write_rows()
        with self.assertRaisesRegex(ValueError, 'strictly increasing'):
            summarize_run(self.root)


if __name__ == '__main__':
    unittest.main()
