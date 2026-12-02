"""ROI training data tests using real exported coordinates and a tiny raw IMG."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from roi_editor.export import export_annotation
from roi_training.dataset import ROIPatchDataset, read_background
from roi_training.prepare import inverse_normalize


class ROIDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        h, w = 500, 80
        yy, xx = np.mgrid[:h, :w]
        raw = (.1 + yy*.001 + xx*.0001 + .02*np.sin(yy/4)).astype(np.float32)
        raw[450:] = np.random.default_rng(9).normal(.1, .005, (50, w))
        raw[170, 45] = np.nan
        self.raw = raw
        self.track = 'S_00000001'
        self.lbl = self.root/(self.track+'.LBL')
        self.img = self.root/(self.track+'.IMG')
        self.img.write_bytes(raw.astype('<f4').tobytes())
        self.lbl.write_text(f'^IMAGE = "{self.img.name}"\nLINES = {h}\nLINE_SAMPLES = {w}\nSAMPLE_TYPE = PC_REAL\nSAMPLE_BITS = 32\n')
        self.region = dict(id='r1', x0=8, x1=72, top=[[8, 50], [71, 50]], bottom=[[8, 350], [71, 350]])
        exported = export_annotation(raw, self.track, 'train', self.lbl, [self.region], self.root/'exports',
                                     context_padding=16, detector={'connection': {'gap_intervals': [[20, 30]]}},
                                     annotation_status='automatic_unreviewed', reviewed=False)
        target = Path(exported['output_dir'])
        annotation = json.loads((target/'annotation.json').read_text())
        self.record = dict(id='tiny:r1',track_id=self.track,split='train',region_id='r1',
                           npz_path=str(target/'region_001.npz'),annotation_path=str(target/'annotation.json'),
                           source_lbl=str(self.lbl),source_img=str(self.img),shape=annotation['exports'][0]['shape'],
                           original_shape=[h, w],regions=[self.region])
        self.norm = dict(kind='signed_asinh_v1', scale=.1, divisor=3., fitted_split='train')
        self.manifest = dict(records=[self.record],normalization=self.norm)

    def dataset(self, **kwargs):
        with patch('roi_training.dataset.load_manifest',return_value=self.manifest):
            return ROIPatchDataset(self.root/'manifest.json',split='train',patch_h=24,patch_w=24,**kwargs)

    def test_validation_samples_shallow_middle_deep_and_reproduces_exactly(self):
        ds = self.dataset(training=False, val_columns=3)
        manifest = ds.evaluation_manifest()
        self.assertEqual(len(manifest), 9)
        centres = []
        for i in range(len(ds)):
            a, b = ds[i], ds[i]
            self.assertTrue(torch.equal(a['noisy'], b['noisy']))
            self.assertEqual(a['stratum'], i//3)
            self.assertEqual(a['actual_stratum'], i//3)
            self.assertEqual(a['noise_seed'], manifest[i]['noise_seed'])
            centres.append(int(a['crop_xyxy_original'][1]))
            self.assertTrue((a['depth_bin'][a['roi_mask']] == i//3).all())
        self.assertGreater(min(centres[6:]), max(centres[:3])+150)

    def test_weight_values_and_original_context_are_preserved(self):
        with patch('roi_training.dataset.load_manifest',return_value=self.manifest):
            ds = ROIPatchDataset(self.root/'manifest.json',split='train',training=False,
                                 patch_h=400,patch_w=100,val_columns=1,noise_scale=0,
                                 bridge_weight=.25,context_weight=.05)
        item = ds[0]
        valid, roi, bridge = (item[k][0].numpy() for k in ('valid_mask','roi_mask','bridge_mask'))
        weight = item['loss_weight'][0].numpy()
        np.testing.assert_array_equal(weight[bridge], .25)
        np.testing.assert_array_equal(weight[roi & ~bridge], 1.)
        np.testing.assert_allclose(weight[valid & ~roi], .05)
        self.assertTrue((weight[~valid] == 0).all())
        recovered = inverse_normalize(item['reflection'][0].numpy(), self.norm)
        x0, y0, x1, y1 = map(int, item['crop_xyxy_original'])
        expected = self.raw[y0:y1,x0:x1]
        np.testing.assert_allclose(recovered[:expected.shape[0], :expected.shape[1]][np.isfinite(expected)],
                                   expected[np.isfinite(expected)], rtol=2e-6)
        self.assertTrue(np.any(recovered[valid & ~roi] != 0))
        self.assertTrue(torch.equal(item['noisy'], item['reflection']))

    def test_training_balances_anchor_bins_and_changes_epoch(self):
        ds = self.dataset(training=True,epoch_size=6,noise_scale=0)
        items = [ds[i] for i in range(6)]
        self.assertEqual([x['stratum'] for x in items], [0,1,2,0,1,2])
        ds.set_epoch(1)
        self.assertNotEqual(items[0]['noise_seed'],ds[0]['noise_seed'])
        self.assertTrue(all(x['loss_weight'].sum()>0 for x in items))

    def test_noise_excludes_all_regions_and_centres_only_valid_background(self):
        extra = dict(id='r2',x0=35,x1=40,top=[[35,460],[39,460]],bottom=[[35,470],[39,470]])
        record = dict(self.record,regions=[self.region, extra])
        noise, valid, start, mean = read_background(record)
        self.assertEqual(start,450)
        self.assertFalse(valid[:,3:72].any())
        self.assertTrue(valid[:,0].all())
        self.assertLess(abs(float(noise[valid].mean())), 1e-7)
        self.assertTrue((noise[~valid]==0).all())

    def test_no_background_and_mismatched_source_fail_explicitly(self):
        full = dict(id='bottom',x0=0,x1=80,top=[[0,440],[79,440]],bottom=[[0,500],[79,500]])
        with self.assertRaisesRegex(ValueError,'No finite bottom background'):
            read_background(dict(self.record,regions=[full]))
        with self.assertRaisesRegex(ValueError,'shape differs'):
            read_background(dict(self.record,original_shape=[501,80]))

    def test_padding_is_invalid_and_does_not_repeat_rows(self):
        with patch('roi_training.dataset.load_manifest',return_value=self.manifest):
            ds=ROIPatchDataset(self.root/'manifest.json',split='train',training=False,
                               patch_h=400,patch_w=100,noise_scale=0,val_columns=1)
        a=ds[0]
        self.assertEqual(tuple(a['noisy'].shape),(1,400,100))
        self.assertFalse(a['valid_mask'][:,332:,:].any())
        self.assertFalse(a['valid_mask'][:,:,80:].any())
        self.assertTrue((a['depth_bin'][:,332:,:]==-1).all())
        self.assertTrue((a['reflection'][:,332:,:]==0).all())


if __name__ == '__main__':
    unittest.main()
