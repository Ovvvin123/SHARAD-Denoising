"""Models against the running-mean reference line, from summaries built with the real aggregation code."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from roi_training import acceptance as acc
from roi_training import acceptance_reference as ref


def block(cls, track, retention, fluctuation, geometry_value):
    layers = [dict(slope=slope, gain=gain, retention=retention, peak_retention=retention, spill=0., z_in=1., z_out=.8)
              for slope in acc.SLOPES for gain in acc.GAINS]
    cells = dict(cells=[1] * 7, input=[2.] * 7, output=[2.] * 7)
    return {'class': cls, 'track_id': track, 'layers': layers, 'brightness': cells,
            'geometry': {key: geometry_value for key in acc.GEOMETRY_KEYS},
            'mean_ratio': 1., 'sigma_ratio': 1., 'cv_in': .5, 'cv_out': fluctuation, 'negative_fraction': 0.,
            'coherent_in': .06, 'coherent_out': .4, 'ratio_mean': 1., 'ratio_log_mean': -.12, 'ratio_log_std': .5,
            'ratio_coherent': .05}


def summary(retention, fluctuation, geometry_value):
    return acc.aggregate([block(cls, f'S_0000000{n}', retention, fluctuation, geometry_value)
                          for n in (1, 2) for cls in ('roi_weak', 'roi_layered', 'pure_noise')])


def document(methods, samples='a' * 64):
    """``methods`` maps a name to (summary, info)."""
    return dict(methods={name: info for name, (_, info) in methods.items()},
                summaries={name: values for name, (values, _) in methods.items()}, samples_sha256=samples)


LINE = {'boxcar129': (summary(.8, .05, .1), dict(kind='along-track running mean of 129 samples in power', width=129)),
        'identity': (summary(1., .5, 1.), dict(kind='no processing')),
        'boxcar9': (summary(1., .2, .6), dict(kind='along-track running mean of 9 samples in power', width=9))}
N2N = dict(kind=ref.N2N_KIND, alpha=1., checkpoint_epoch=40, passes=8)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, folder, content):
        path = self.root / folder / 'summary.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(content), encoding='utf-8')
        return path.parent

    def test_line_is_ordered_by_width_and_must_be_complete(self):
        line = ref.reference_line(document(LINE))
        self.assertEqual([row['width'] for row in line], [1, 9, 129])
        self.assertEqual([row['label'] for row in line], ['不处理', '横向 9 点平均', '横向 129 点平均'])
        self.assertAlmostEqual(line[1]['reduction'], 2.5)
        self.assertAlmostEqual(line[2]['slope06'], .1)
        with self.assertRaisesRegex(ValueError, 'no processing'):
            ref.reference_line(document({name: value for name, value in LINE.items() if name != 'identity'}))
        worse = dict(LINE, boxcar17=(summary(1., .3, .5), dict(kind='running mean', width=17)))
        with self.assertRaisesRegex(ValueError, 'less fluctuation'):
            ref.reference_line(document(worse))

    def test_line_is_read_at_the_fluctuation_of_the_model(self):
        line = ref.reference_line(document(LINE))
        middle = ref.at_same_fluctuation(line, math.sqrt(.2 * .05))          # half way from 9 to 129 in log fluctuation
        self.assertAlmostEqual(middle['slope06'], .35)
        self.assertAlmostEqual(middle['weak_retention'], .9)
        self.assertAlmostEqual(middle['width'], math.sqrt(9 * 129))
        self.assertEqual((middle['between'], middle['beyond']), ([9, 129], None))
        exact = ref.at_same_fluctuation(line, .2)
        self.assertAlmostEqual(exact['short'], .6)
        cleaner = ref.at_same_fluctuation(line, .03)
        self.assertEqual((cleaner['beyond'], cleaner['width'], cleaner['slope06']), ('cleaner_than_the_widest', 129., .1))
        self.assertEqual(ref.at_same_fluctuation(line, .6)['beyond'], 'noisier_than_the_input')

    def test_models_are_named_from_what_was_measured(self):
        line_dir = self.write('line', document(LINE))
        models = document({'n2n_e040': (summary(.42, .03, .5), N2N),
                           'best_roi': (summary(.63, .27, .9), dict(kind=ref.ROI_KIND))})
        model_dir = self.write('models', models)
        report = ref.build(line_dir, [(model_dir, 'n2n_e040', None), (model_dir, 'best_roi', None)])
        first, second = report['models']
        self.assertEqual((first['label'], first['family_label'], first['tag']), ('N2N α=1（第 40 轮，K=8）', 'N2N α=1', '第 40 轮'))
        self.assertEqual((second['label'], second['family'], second['tag']), ('旧基线 best', 'roi_v1', 'best'))
        self.assertEqual(first['reference_at_same_fluctuation']['beyond'], 'cleaner_than_the_widest')
        self.assertEqual(second['reference_at_same_fluctuation']['between'], [1, 9])
        text = ref.markdown(report, 'title')
        self.assertIn('| 横向 9 点平均 | 0.200 | 2.5 | 100% / 100% / 100% |', text)
        self.assertIn('| N2N α=1（第 40 轮，K=8） | 0.030 | 比最宽的 129 列还干净 | 42% / 80% | 0.50 / 0.10 |', text)
        with self.assertRaisesRegex(ValueError, 'No method'):
            ref.build(line_dir, [(model_dir, 'missing', None)])
        other = self.write('other_blocks', document({'n2n_e040': (summary(.4, .03, .5), N2N)}, samples='b' * 64))
        with self.assertRaisesRegex(ValueError, 'different acceptance blocks'):
            ref.build(line_dir, [(other, 'n2n_e040', None)])

    def test_numbers_avoid_neighbouring_markers_and_groups_share_a_legend_entry(self):
        models = [dict(reduction=13.1), dict(reduction=16.6), dict(reduction=1.9), dict(reduction=1.8), dict(reduction=2.9)]
        self.assertEqual(ref.label_sides(models), ['left', 'right', 'right', 'right', 'right'])
        self.assertEqual(ref.label_sides(models, near=2.2), ['left', 'right', 'left', 'left', 'right'])
        epochs = [dict(family_label='N2N α=1', tag='第 8 轮'), dict(family_label='N2N α=1', tag='第 40 轮')]
        self.assertEqual(ref.family_legend(epochs), 'N2N α=1（第 8、40 轮）')
        self.assertEqual(ref.family_legend([dict(family_label='旧基线', tag='best'), dict(family_label='旧基线', tag='last')]),
                         '旧基线（best、last）')
        self.assertEqual(ref.family_legend([dict(family_label='other', tag='')]), 'other')

    def test_command_writes_table_numbers_and_figure(self):
        line_dir = self.write('line', document(LINE))
        model_dir = self.write('models', document({'n2n_e040': (summary(.42, .03, .5), N2N),
                                                   'n2n_e008': (summary(.47, .04, .5), dict(N2N, checkpoint_epoch=8))}))
        out = self.root / 'reference'
        ref.main(['--line', str(line_dir), '--point', f'{model_dir}:n2n_e008', '--point', f'{model_dir}:n2n_e040=正式模型',
                  '--out_dir', str(out)])
        report = json.loads((out / 'reference.json').read_text(encoding='utf-8'))
        self.assertEqual([row['width'] for row in report['line']], [1, 9, 129])
        self.assertEqual([model['label'] for model in report['models']], ['N2N α=1（第 8 轮，K=8）', '正式模型'])
        self.assertFalse(report['clean_ground_truth'])
        self.assertIn('同样的降噪量下', (out / 'reference.md').read_text(encoding='utf-8'))
        self.assertGreater((out / 'reference.png').stat().st_size, 1000)
        with self.assertRaises(FileExistsError):
            ref.main(['--line', str(line_dir), '--out_dir', str(out)])


if __name__ == '__main__':
    unittest.main()
