"""Manifest provenance, train-only statistics, and reversible layer amplitudes."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiment_utils import atomic_json
from roi_editor.export import export_annotation
from roi_training.prepare import build_manifest, inverse_normalize, load_manifest, normalize


class ROIPrepareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.batch, self.manual = self.root/'batch', self.root/'manual'
        self.batch.mkdir(); self.manual.mkdir()
        self.entries = []
        self.splits = {'train': [], 'val': [], 'test': []}
        self.labels = {}

    def make_track(self, number, split, value, automatic=True):
        track = f'S_{number:08d}'
        raw = np.full((64, 48), value, dtype=np.float32)
        raw[22:25, 8:40] *= 2  # Different layers must retain different amplitudes.
        img = self.root/f'{track}_rgram.img'
        raw.astype('<f4').tofile(img)
        lbl = img.with_suffix('.lbl')
        lbl.write_text(f'^IMAGE = "{img.name}"\nLINES = 64\nLINE_SAMPLES = 48\nSAMPLE_TYPE = PC_REAL\nSAMPLE_BITS = 32\n')
        self.labels[track] = lbl
        self.splits[split].append(f'{track}_dataset.npz')
        if automatic:
            result = self.save(raw, track, split, self.batch, human=False)
            folder = Path(result['output_dir'])
            self.entries.append(dict(track=track, source_split=split,
                annotation_path=str((folder/'annotation.json').relative_to(self.batch)),
                npz_path=str((folder/'region_001.npz').relative_to(self.batch))))
        return track, raw

    def save(self, raw, track, split, root, human, two=False):
        region = dict(id='r1', x0=8, x1=40, top=[[8, 12], [39, 12]], bottom=[[8, 44], [39, 44]])
        regions = [region]
        if two:
            regions = [dict(id='r1', x0=8, x1=22, top=[[8, 12], [21, 12]], bottom=[[8, 44], [21, 44]]),
                       dict(id='r2', x0=26, x1=40, top=[[26, 12], [39, 12]], bottom=[[26, 44], [39, 44]])]
        return export_annotation(raw, track, split, self.labels[track], regions, root,
            context_padding=2, reviewed=human,
            annotation_status='human_reviewed' if human else 'automatic_unreviewed')

    def prepare(self, out='prepared'):
        split_path = self.root/'split.json'
        atomic_json(split_path, {'files': self.splits})
        atomic_json(self.batch/'training_candidates.json',
                    dict(schema='radar_roi_training_candidates_v1', entries=self.entries))
        return build_manifest(self.batch, self.manual, split_path, self.root/out,
                              samples_per_track=1024, seed=9)

    def test_manual_versions_and_new_manual_tracks_are_selected(self):
        track, raw = self.make_track(1, 'train', 2.)
        self.make_track(2, 'val', 3.)
        self.make_track(3, 'test', 4.)
        fourth, raw4 = self.make_track(4, 'train', 5., automatic=False)
        self.save(raw, track, 'train', self.manual, human=True)
        latest = self.save(raw, track, 'train', self.manual, human=True, two=True)
        self.save(raw4, fourth, 'train', self.manual, human=True)
        # An unpublished folder must not override a complete manual export.
        pending = self.manual/track/'.pending_z'
        pending.mkdir()
        (pending/'annotation.json').write_text('{broken')
        manifest = self.prepare()
        records = [r for r in manifest['records'] if r['track_id'] == track]
        self.assertEqual(len(records), 2)
        self.assertTrue(all(r['annotation_path'] == str(Path(latest['output_dir'])/'annotation.json') for r in records))
        self.assertTrue(all(len(r['regions']) == 2 for r in records))
        self.assertEqual(manifest['track_counts_by_split'], dict(train=2, val=1, test=1))
        self.assertEqual(manifest['region_counts_by_split'], dict(train=3, val=1, test=1))
        self.assertEqual(manifest['annotation_track_counts']['human_reviewed'], 2)
        self.assertEqual(load_manifest(self.root/'prepared/manifest.json')['schema'], manifest['schema'])
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_statistics_use_only_training_data(self):
        self.make_track(1, 'train', 2.)
        track, raw = self.make_track(2, 'val', 3.)
        first = self.prepare('first')['normalization']
        raw *= 1e8
        self.save(raw, track, 'val', self.manual, human=True)
        second = self.prepare('second')['normalization']
        self.assertEqual(first, second)
        self.assertEqual(first['track_count'], 1)
        self.assertEqual(first['absolute_median'], 2.)

    def test_signed_transform_roundtrip_and_no_clipping(self):
        norm = dict(kind='signed_asinh_v1', scale=.02, divisor=2.)
        values = np.array([-100., -.2, 0., .01, .5, 100.], dtype=np.float32)
        encoded = normalize(values, norm)
        self.assertTrue(np.all(np.diff(encoded) > 0))
        self.assertLess(encoded[0], -1)
        self.assertGreater(encoded[-1], 1)
        np.testing.assert_allclose(inverse_normalize(encoded, norm), values, rtol=1e-6)
        with self.assertRaises(ValueError):
            inverse_normalize(np.array([10000.]), norm)

    def test_conflicting_official_split_fails(self):
        self.make_track(1, 'train', 2.)
        self.entries[0]['source_split'] = 'val'
        with self.assertRaisesRegex(ValueError, 'split conflict'):
            self.prepare()

    def test_missing_npz_and_changed_frozen_source_fail(self):
        self.make_track(1, 'train', 2.)
        manifest = self.prepare()
        source = Path(manifest['records'][0]['source_lbl'])
        source.write_text(source.read_text()+'\n/* changed */\n')
        with self.assertRaisesRegex(ValueError, 'Frozen source changed'):
            load_manifest(self.root/'prepared/manifest.json')
        Path(manifest['records'][0]['npz_path']).unlink()
        with self.assertRaises(FileNotFoundError):
            self.prepare('new')

    def test_malformed_manifest_and_split_overlap_rejected(self):
        self.make_track(1, 'train', 2.)
        manifest = self.prepare()
        bad = copy.deepcopy(manifest)
        bad['records'].append(copy.deepcopy(bad['records'][0]))
        atomic_json(self.root/'bad.json', bad)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            load_manifest(self.root/'bad.json', verify_files=False)
        bad = copy.deepcopy(manifest)
        bad['normalization']['fitted_split'] = 'all'
        atomic_json(self.root/'bad.json', bad)
        with self.assertRaisesRegex(ValueError, 'training tracks only'):
            load_manifest(self.root/'bad.json', verify_files=False)
        self.splits['test'] = self.splits['train'][:]
        with self.assertRaisesRegex(ValueError, 'split overlap'):
            self.prepare('overlap')


if __name__ == '__main__':
    unittest.main()
