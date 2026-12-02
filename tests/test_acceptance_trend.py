"""Acceptance numbers over epochs, from summaries built with the real aggregation and gate code."""
import json
from pathlib import Path
import tempfile
import unittest

from roi_training import acceptance as acc
from roi_training import acceptance_trend as trend


def block(cls, track, retention, mean_ratio, separation):
    layers = [dict(slope=slope, gain=gain, retention=retention, peak_retention=retention, spill=0., z_in=1., z_out=.8)
              for slope in acc.SLOPES for gain in acc.GAINS]
    cells = dict(cells=[1] * 7, input=[2.] * 7, output=[2. * mean_ratio] * 7)
    geometry = {key: .6 for key in acc.GEOMETRY_KEYS}
    geometry['double_valley_contrast'] = separation
    return {'class': cls, 'track_id': track, 'layers': layers, 'brightness': cells, 'geometry': geometry,
            'mean_ratio': mean_ratio, 'sigma_ratio': 1., 'cv_in': .5, 'cv_out': .04, 'negative_fraction': 0.,
            'coherent_in': .06, 'coherent_out': .4, 'ratio_mean': 1., 'ratio_log_mean': -.12, 'ratio_log_std': .5,
            'ratio_coherent': .05}


def summary_document(epoch, retention, separation=.4, mean_ratio=.99, passes=8, samples='a' * 64, extra_method=False):
    name = f'n2n_e{epoch:03d}'
    rows = [block(cls, f'S_0000000{n}', retention, mean_ratio, separation)
            for n in (1, 2) for cls in ('roi_weak', 'roi_layered', 'pure_noise')]
    summaries = {name: acc.aggregate(rows)}
    validation = dict(epoch=epoch, mse=.14 - .0005 * epoch, noise_bound=.1258, clean_mse=.04)
    methods = {'identity': dict(kind='no processing'),
               name: dict(kind=trend.KIND, checkpoint_epoch=epoch, passes=passes, checkpoint_sha256='c' * 64,
                          validation=validation)}
    if extra_method:
        methods['other'] = dict(methods[name])
    return dict(methods=methods, summaries=summaries, samples_sha256=samples,
                gate2=acc.gate2_v1(summaries, name, validation))


class TrendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runs = Path(self.temp.name) / 'runs'

    def write(self, folder, document):
        path = self.runs / folder / 'summary.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(document), encoding='utf-8')

    def three_epochs(self):
        self.write('epoch_012', summary_document(12, .70, separation=.6))
        self.write('epoch_004', summary_document(4, .46, separation=.36))
        self.write('epoch_008', summary_document(8, .58, separation=.5))

    def test_rows_are_ordered_by_epoch_and_carry_the_acceptance_numbers(self):
        self.three_epochs()
        rows = trend.collect(self.runs)
        self.assertEqual([row['epoch'] for row in rows], [4, 8, 12])
        first = rows[0]
        self.assertAlmostEqual(first['classes']['roi_weak']['retention']['+10%'], .46)
        self.assertAlmostEqual(first['classes']['roi_weak']['geometry']['double_valley_contrast'], .36)
        self.assertAlmostEqual(first['classes']['pure_noise']['output_fluctuation'], .04)
        self.assertAlmostEqual(first['validation']['mse'], .138)
        self.assertEqual(first['gate2_failed'], 3 * len(acc.GAINS))          # every retention check, nothing else
        self.assertFalse(first['gate2_passed'])
        self.assertAlmostEqual(first['brightest_bin_mean_ratio'], .99)

    def test_summary_reports_the_change_and_the_best_epoch(self):
        self.three_epochs()
        summary = trend.summarize(trend.collect(self.runs))
        self.assertAlmostEqual(summary['change_first_to_last']['roi_weak_retention_plus_10'], .24)
        self.assertAlmostEqual(summary['change_first_to_last']['double_valley_contrast'], .24)
        self.assertEqual((summary['best_epoch_for_weak_layers'], summary['any_epoch_passes_gate2']), (12, False))
        self.assertEqual(summary['fewest_failed_checks'], 3 * len(acc.GAINS))
        report = trend.markdown(summary, 'title')
        self.assertIn('| 4 | 0.1380 | 46% / 46% / 46% |', report)
        self.assertIn('+24 个百分点', report)
        self.assertIn('没有哪一轮通过关卡 2', report)
        self.write('epoch_016', summary_document(16, .9, separation=.9))
        passing = trend.summarize(trend.collect(self.runs))
        self.assertTrue(passing['any_epoch_passes_gate2'])
        self.assertIn('有的轮次通过了关卡 2', trend.markdown(passing, 'title'))

    def test_mixed_or_ambiguous_inputs_are_refused(self):
        with self.assertRaises(ValueError):
            trend.collect(self.runs)                                            # nothing there
        self.three_epochs()
        self.write('other_samples', summary_document(16, .7, samples='b' * 64))
        with self.assertRaisesRegex(ValueError, 'different acceptance blocks'):
            trend.collect(self.runs)
        (self.runs / 'other_samples' / 'summary.json').write_text(json.dumps(summary_document(16, .7, passes=1)))
        with self.assertRaisesRegex(ValueError, 'numbers of passes'):
            trend.collect(self.runs)
        (self.runs / 'other_samples' / 'summary.json').write_text(json.dumps(summary_document(8, .7)))
        with self.assertRaisesRegex(ValueError, 'same epoch'):
            trend.collect(self.runs)
        (self.runs / 'other_samples' / 'summary.json').write_text(json.dumps(summary_document(16, .7, extra_method=True)))
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            trend.collect(self.runs)

    def test_end_labels_are_moved_apart_only_where_they_would_overlap(self):
        self.assertEqual(trend.label_positions([.37, .62, .9], .06), [.37, .62, .9])      # far apart: untouched
        close = trend.label_positions([.63, .37, .62], .06)                               # given in line order
        self.assertAlmostEqual(close[1], .37)
        self.assertAlmostEqual(close[0] - close[2], .06)                                  # separated by the gap
        self.assertAlmostEqual((close[0] + close[2]) / 2, .625)                           # around their middle
        self.assertGreater(close[0], close[2])                                            # order kept
        three = trend.label_positions([.50, .51, .52], .06)
        self.assertTrue(all(b - a >= .06 - 1e-6 for a, b in zip(three, three[1:])))
        self.assertAlmostEqual(sum(three) / 3, .51, places=3)

    def test_command_writes_table_numbers_and_figure(self):
        self.three_epochs()
        out = Path(self.temp.name) / 'trend'
        trend.main(['--runs_dir', str(self.runs), '--out_dir', str(out)])
        self.assertEqual(json.loads((out / 'trend.json').read_text(encoding='utf-8'))['epochs'], [4, 8, 12])
        self.assertIn('弱层保留率', (out / 'trend.md').read_text(encoding='utf-8'))
        self.assertGreater((out / 'trend.png').stat().st_size, 1000)
        with self.assertRaises(FileExistsError):
            trend.main(['--runs_dir', str(self.runs), '--out_dir', str(out)])


if __name__ == '__main__':
    unittest.main()
