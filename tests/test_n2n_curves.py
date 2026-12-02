"""Report of a Noisier2Noise run, from a hand-written training log."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from roi_training import curves_n2n

ADDED = 0.252                                  # power of the added speckle on the validation patches


def log_row(epoch, val, train=None, alarm=False):
    row = dict(epoch=epoch, train_selection_loss=train if train is not None else val + 0.01,
               val_selection_loss=val, val_weighted_loss=val - 0.001, val_selection_identity_mse=ADDED,
               val_selection_clean_mse=4 * (val - ADDED / 2), val_roi_mean_error=0.002,
               val_below_noise_bound=alarm, epoch_seconds=300., train_amp_skipped_updates=0)
    for offset, key in zip((-0.004, 0., 0.004), ('shallow', 'middle', 'deep')):
        row.update({f'val_{key}_mse': val + offset, f'val_{key}_identity_mse': ADDED,
                    f'val_{key}_clean_mse': 4 * (val + offset - ADDED / 2)})
    return row


class CurvesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name) / 'run'
        self.run.mkdir()
        self.write_contract()

    def write_contract(self, pipeline='roi_training_n2n_v1', alpha=1.):
        (self.run / 'contract.json').write_text(json.dumps(dict(pipeline=pipeline, settings=dict(alpha=alpha, epochs=8))))

    def write_log(self, rows):
        with open(self.run / 'train_log.csv', 'w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def summary(self, rows, **contract):
        self.write_contract(**contract)
        self.write_log(rows)
        return curves_n2n.summarize(curves_n2n.load_log(self.run), json.loads((self.run / 'contract.json').read_text()))

    def test_numbers_follow_the_log(self):
        summary = self.summary([log_row(1, 0.170), log_row(2, 0.140), log_row(3, 0.136)])
        self.assertEqual((summary['epochs_logged'], summary['epochs_planned'], summary['best_epoch']), (3, 8, 3))
        last = summary['last']
        self.assertAlmostEqual(last['noise_bound'], ADDED / 2)
        self.assertAlmostEqual(last['above_bound'], 0.136 - ADDED / 2)
        self.assertAlmostEqual(last['clean_mse'], 4 * (0.136 - ADDED / 2))
        self.assertAlmostEqual(last['depth']['deep']['mse'], 0.140)
        self.assertTrue(summary['within_gate2_mse_window'] and summary['still_improving'])
        self.assertEqual(summary['alarm_epochs'], [])
        self.assertAlmostEqual(summary['total_minutes'], 15.)
        self.assertFalse(summary['clean_ground_truth'])

    def test_window_alarm_and_plateau(self):
        above = self.summary([log_row(1, 0.170), log_row(2, 0.155), log_row(3, 0.156)])
        self.assertFalse(above['within_gate2_mse_window'] or above['still_improving'])
        self.assertEqual(above['best_epoch'], 2)
        below = self.summary([log_row(1, 0.170), log_row(2, 0.120, alarm=True)])
        self.assertEqual(below['alarm_epochs'], [2])
        self.assertFalse(below['within_gate2_mse_window'])
        self.assertIn('警报', curves_n2n.markdown(below, self.run))
        other = self.summary([log_row(1, 0.140)], alpha=0.5)
        self.assertFalse(other['within_gate2_mse_window'] or other['still_improving'])

    def test_another_alpha_gets_a_reference_instead_of_a_bound(self):
        added = 0.25 * ADDED                                   # the log holds the power actually added, alpha^2 * sigma^2
        rows = []
        for epoch, val in ((1, 0.060), (2, 0.056)):
            row = log_row(epoch, val)
            row.update({key: ('' if key.endswith('clean_mse') else added if key.endswith('identity_mse') else value)
                        for key, value in row.items()})
            rows.append(row)
        summary = self.summary(rows, alpha=0.5)
        last = summary['last']
        self.assertFalse(summary['reference_is_bound'] or summary['within_gate2_mse_window'])
        self.assertIsNone(last['noise_bound'])
        self.assertIsNone(last['clean_mse'])
        self.assertAlmostEqual(last['noise_reference'], added / 1.25)
        self.assertAlmostEqual(last['above_bound'], 0.056 - added / 1.25)
        report = curves_n2n.markdown(summary, self.run)
        self.assertIn('| 轮次 | 训练 MSE | 验证 MSE | 参考值 | 高出参考值 |', report)
        self.assertIn('| 2 | 0.0660 | 0.0560 | 0.0504 | +0.0056 | — | +0.0020 |', report)
        self.assertIn('α = 0.5 时没有严格的下限', report)
        self.assertNotIn('线性滤波器', report)
        self.assertNotIn('警报**', report)
        out = Path(self.temp.name) / 'curves_half'
        curves_n2n.main(['--run_dir', str(self.run), '--out_dir', str(out)])
        self.assertGreater((out / 'curves.png').stat().st_size, 1000)
        strict = self.summary([log_row(1, 0.140)])
        self.assertTrue(strict['reference_is_bound'])
        self.assertAlmostEqual(strict['last']['noise_reference'], strict['last']['noise_bound'])

    def test_a_log_written_twice_is_refused(self):
        self.write_log([log_row(1, 0.17), log_row(2, 0.14), log_row(2, 0.14)])
        with self.assertRaisesRegex(ValueError, 'written twice'):
            curves_n2n.load_log(self.run)

    def test_command_writes_report_and_figure_into_a_new_directory(self):
        self.write_log([log_row(1, 0.170), log_row(2, 0.140), log_row(3, 0.136)])
        out = Path(self.temp.name) / 'curves'
        curves_n2n.main(['--run_dir', str(self.run), '--out_dir', str(out)])
        self.assertEqual(json.loads((out / 'summary.json').read_text(encoding='utf-8'))['best_epoch'], 3)
        report = (out / 'summary.md').read_text(encoding='utf-8')
        self.assertIn('| 3 | 0.1460 | 0.1360 | 0.1260 | +0.0100 | 0.0400 | +0.0020 |', report)
        self.assertIn('没有哪一轮低于下限', report)
        self.assertGreater((out / 'curves.png').stat().st_size, 1000)
        with self.assertRaises(FileExistsError):
            curves_n2n.main(['--run_dir', str(self.run), '--out_dir', str(out)])
        self.write_contract(pipeline='roi_training_v1')
        with self.assertRaises(ValueError):
            curves_n2n.main(['--run_dir', str(self.run), '--out_dir', str(Path(self.temp.name) / 'other')])


if __name__ == '__main__':
    unittest.main()
