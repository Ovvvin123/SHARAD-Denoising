import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from roi_editor import batch_icebody as batch
from roi_editor.batch import write_json
from roi_editor.export import raster_boundaries, validate_regions
from roi_editor.test_icebody import radargram


def dense_region(x0=100, x1=700):
    x = np.arange(x0, x1)
    top = (2300 + 40 * np.sin(x / 37)).astype(np.int64)
    bottom = top + 300 + (25 * np.cos(x / 23)).astype(np.int64)
    inferred = np.zeros(len(x), bool)
    inferred[50:120] = inferred[400:410] = True
    return dict(x0=x0, x1=x1, top=top, bottom=bottom, inferred=inferred, inferred_fraction=float(inferred.mean()),
                ground_reference=dict(left=True, right=False), base_above_ground_rows=12.345,
                touches_track_edge=False, contains_data_gap=True)


def note(**changes):
    base = dict(x0=100, x1=700, inferred_fraction=.1, inferred_intervals=[[150, 220]],
                ground_reference=dict(left=True, right=True), touches_track_edge=False, contains_data_gap=False)
    return {**base, **changes}


def weight(flags):
    return sum(batch.FLAGS[flag][0] for flag in flags)


class EditableRegionTests(unittest.TestCase):
    def test_editable_boundaries_stay_within_two_samples_and_inferred_columns_are_recorded(self):
        region = dense_region()
        regions, notes = batch.editable_regions(dict(regions=[region]), 3600)
        clean = validate_regions(regions, (3600, 1000))
        top, bottom = raster_boundaries(clean[0])
        self.assertLessEqual(np.abs(top - region['top']).max(), 3)
        self.assertLessEqual(np.abs(bottom - region['bottom']).max(), 3)
        self.assertLess(len(regions[0]['top']), 200)
        self.assertEqual((regions[0]['id'], regions[0]['x0'], regions[0]['x1']), ('icebody-1', 100, 700))
        self.assertEqual(notes[0]['inferred_intervals'], [[150, 220], [500, 510]])
        self.assertEqual((notes[0]['base_above_ground_rows'], notes[0]['contains_data_gap']), (12.3, True))
        json.dumps(notes, allow_nan=False)

    def test_no_region_gives_empty_lists(self):
        self.assertEqual(batch.editable_regions(dict(regions=[]), 3600), ([], []))


class FlagTests(unittest.TestCase):
    def flags(self, notes, previous=((120, 690),), jumps=0):
        return batch.review_flags(1000, jumps, notes, None if previous is None else list(previous))

    def test_clean_track_has_no_flags(self):
        self.assertEqual(self.flags([note()]), [])

    def test_columns_without_data_inside_a_region_come_first(self):
        flags = self.flags([note(contains_data_gap=True)])
        self.assertEqual(flags, ['data_gap_inside_ice_body'])
        self.assertGreaterEqual(weight(flags), batch.LIKELY_WRONG)

    def test_inferred_base_is_judged_per_region_and_for_the_whole_track(self):
        self.assertEqual(self.flags([note(inferred_fraction=.2)]), [])
        self.assertEqual(self.flags([note(inferred_fraction=.25)]), ['base_partly_inferred'])
        self.assertEqual(self.flags([note(inferred_fraction=.35)]), ['region_base_partly_inferred', 'base_partly_inferred'])
        self.assertEqual(self.flags([note(inferred_fraction=.5)]), ['base_largely_inferred', 'region_base_partly_inferred'])
        self.assertEqual(self.flags([note(inferred_fraction=.7)]), ['region_base_mostly_inferred', 'base_largely_inferred'])
        self.assertEqual(self.flags([note(inferred_fraction=.9)]), ['region_base_almost_all_inferred', 'base_largely_inferred'])
        # A small region whose base is nowhere seen, beside a large clean one: the region counts, the track share does not.
        beside = [note(x0=100, x1=600, inferred_fraction=.05), note(x0=610, x1=700, inferred_fraction=.95)]
        self.assertEqual(self.flags(beside), ['region_base_almost_all_inferred'])
        self.assertGreaterEqual(weight(self.flags(beside)), batch.LIKELY_WRONG)

    def test_a_long_stretch_without_a_visible_base_is_reported_even_when_its_share_is_small(self):
        self.assertEqual(self.flags([note(inferred_intervals=[[150, 349]])]), [])
        flags = self.flags([note(inferred_intervals=[[150, 350]])])
        self.assertEqual(flags, ['long_inferred_stretch'])
        self.assertGreaterEqual(weight(flags), batch.LISTED_FROM)

    def test_disagreement_with_the_previous_mask_is_reported(self):
        self.assertEqual(self.flags([]), ['no_ice_body_but_previous_mask_had_one'])
        self.assertEqual(self.flags([], previous=()), ['no_ice_body_detected'])
        self.assertEqual(self.flags([note()], previous=()), ['ice_body_only_in_new_mask'])
        self.assertEqual(self.flags([note(x0=100, x1=300)], previous=[(250, 900)]), ['covers_less_than_half_of_previous_mask'])
        self.assertEqual(self.flags([note(x0=100, x1=500)], previous=[(100, 690)]), ['narrower_than_previous_mask'])
        self.assertEqual(self.flags([note(x0=100, x1=900)], previous=[(300, 600)]), ['much_wider_than_previous_mask'])

    def test_without_a_previous_batch_nothing_is_compared(self):
        self.assertEqual(self.flags([note()], previous=None), [])
        self.assertEqual(self.flags([], previous=None), ['no_ice_body_detected'])

    def test_surface_jumps_ground_and_track_end(self):
        self.assertEqual(self.flags([note()], jumps=3), ['surface_discontinuities'])
        flags = self.flags([note(ground_reference=dict(left=False, right=False), touches_track_edge=True)])
        self.assertEqual(flags, ['no_ground_reference', 'ice_body_reaches_track_end'])

    def test_light_reasons_alone_never_put_a_track_on_the_list(self):
        light = [flag for flag, (value, _) in batch.FLAGS.items() if value < batch.LISTED_FROM]
        self.assertEqual(set(light), {'no_ground_reference', 'ice_body_only_in_new_mask', 'much_wider_than_previous_mask',
                                      'ice_body_reaches_track_end'})
        # 'only in new mask' and 'much wider' exclude each other, so the heaviest possible combination is:
        worst = self.flags([note(x0=0, x1=1000, ground_reference=dict(left=False, right=False), touches_track_edge=True)],
                           previous=())
        self.assertEqual(worst, ['no_ground_reference', 'ice_body_only_in_new_mask', 'ice_body_reaches_track_end'])
        self.assertLess(weight(worst), batch.LISTED_FROM)
        self.assertLess(weight([flag for flag in light if flag != 'much_wider_than_previous_mask']), batch.LISTED_FROM)

    def test_every_other_reason_is_listed_and_the_order_follows_the_table(self):
        for flag, (value, text) in batch.FLAGS.items():
            self.assertTrue(text)
            if flag not in ('no_ground_reference', 'ice_body_only_in_new_mask', 'much_wider_than_previous_mask',
                            'ice_body_reaches_track_end'):
                self.assertGreaterEqual(value, batch.LISTED_FROM, flag)
        both = self.flags([note(inferred_fraction=.9, contains_data_gap=True)], jumps=2)
        self.assertEqual(both, [flag for flag in batch.FLAGS if flag in both])
        self.assertEqual(set(batch.flag_legend()['flag_meanings']), set(batch.FLAGS))


class TrackTests(unittest.TestCase):
    def test_track_is_exported_in_the_format_the_editor_and_training_read(self):
        raw, surface, thickness = radargram(mound=(450, 1150), no_base=(740, 860))
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(batch, 'read_rgram_img_from_lbl', return_value=(raw, {})):
            record = batch.process_track('S_00000001', 'synthetic.lbl', 'val', folder, None)
            self.assertEqual((record['status'], record['shape']), ('automatic', [3600, 1600]), record.get('error'))
            root = Path(folder) / 'S_00000001'
            self.assertEqual(json.loads((root / 'result.json').read_text(encoding='utf-8'))['proposal'], record['proposal'])
            for name in ('overview.jpg', 'thumb.jpg'):
                self.assertGreater((root / name).stat().st_size, 1000)
            target = root / record['export']['version']
            annotation = json.loads((target / 'annotation.json').read_text(encoding='utf-8'))
            self.assertEqual((annotation['annotation_status'], annotation['reviewed']), ('automatic_unreviewed', False))
            self.assertEqual(annotation['regions'], record['proposal']['regions'])
            self.assertEqual(annotation['detector']['name'], batch.DETECTOR)
            self.assertEqual(annotation['detector']['connection']['gap_intervals'], [])
            region = annotation['regions'][0]
            with np.load(target / 'region_001.npz', allow_pickle=False) as z:
                x0, y0, x1, y1 = map(int, z['bbox_xyxy_exclusive'])
                np.testing.assert_array_equal(z['input_raw'], raw[y0:y1, x0:x1])
                self.assertEqual(batch.stored_shape(target / 'region_001.npz', 'input_raw'), (y1 - y0, x1 - x0))
                self.assertFalse(z['bridge_mask'].any())
                self.assertTrue(z['roi_mask'].any())
                top, bottom = raster_boundaries(region)
                np.testing.assert_array_equal(z['top_row_original'], top)
                columns = np.arange(region['x0'], region['x1'])
                thick = thickness[columns] > 150
                self.assertLess(np.median(np.abs(bottom[thick] - (surface + thickness)[columns][thick] - 16)), 25)
            item = batch.manifest_item(record)
            self.assertEqual((item['status'], item['candidate_count'], item['flags']), ('automatic', 1, []))
            self.assertTrue(60 <= item['connected_gap_columns'] <= 200 and item['largest_gap_columns'] >= 60)
            self.assertEqual(item['attention'], 0)

    def test_ground_only_track_and_failures_are_recorded_without_an_export(self):
        raw, _, _ = radargram(mound=None)
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(batch, 'read_rgram_img_from_lbl', return_value=(raw, {})):
                record = batch.process_track('S_00000002', 'synthetic.lbl', 'train', folder, None)
            self.assertEqual((record['status'], record['export'], record['proposal']['regions']), ('no_candidate', None, []))
            item = batch.manifest_item(record)
            self.assertEqual((item['flags'], item['attention']), (['no_ice_body_detected'], batch.FLAGS['no_ice_body_detected'][0]))
            with patch.object(batch, 'read_rgram_img_from_lbl', side_effect=OSError('unreadable')):
                failed = batch.process_track('S_00000003', 'synthetic.lbl', 'train', folder, None)
            self.assertEqual((failed['status'], failed['error']), ('failed', 'unreadable'))
            item = batch.manifest_item(failed)
            self.assertEqual((item['flags'], item['attention']), (['processing_failed'], 100))
            self.assertTrue((Path(folder) / 'S_00000003' / 'thumb.jpg').is_file())


class AttentionTests(unittest.TestCase):
    def batch_of_three(self, folder):
        """An ice body, a ground-only track and a failure, summarised the way `run` leaves a complete batch."""
        ice, _, _ = radargram(mound=(450, 1150), no_base=(740, 860))
        ground, _, _ = radargram(mound=None)
        records = []
        for track, raw in (('S_00000001', ice), ('S_00000002', ground)):
            with patch.object(batch, 'read_rgram_img_from_lbl', return_value=(raw, {})):
                records.append(batch.process_track(track, 'synthetic.lbl', 'val', folder, None))
        with patch.object(batch, 'read_rgram_img_from_lbl', side_effect=OSError('unreadable')):
            records.append(batch.process_track('S_00000003', 'synthetic.lbl', 'train', folder, None))
        write_json(Path(folder) / 'run_config.json', dict(previous_batch=None))
        write_json(Path(folder) / 'batch_summary.json', dict(status='complete', total=3, mask_kind='icebody',
                                                             items=[batch.manifest_item(r) for r in records]))
        return records

    def test_reasons_are_worked_out_again_from_what_the_run_stored(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.batch_of_three(root)
            # A result written under an earlier rule: the stored reason is stale and the notes say the base is unseen.
            path = root / 'S_00000001' / 'result.json'
            record = json.loads(path.read_text(encoding='utf-8'))
            record['proposal']['review_reasons'] = ['no_ground_reference']
            record['proposal']['detector']['regions'][0]['inferred_fraction'] = .95
            write_json(path, record)
            before = (root / 'S_00000001' / record['export']['version'] / 'annotation.json').read_bytes()

            first, second = batch.attention(root)

            self.assertEqual([row['track'] for row in first], ['S_00000001', 'S_00000003'])
            self.assertEqual([row['track'] for row in second], ['S_00000002'])
            expected = ['region_base_almost_all_inferred', 'base_largely_inferred']
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['proposal']['review_reasons'], expected)
            summary = json.loads((root / 'batch_summary.json').read_text(encoding='utf-8'))
            by_track = {item['track']: item for item in summary['items']}
            self.assertEqual(by_track['S_00000001']['flags'], expected)
            self.assertEqual(by_track['S_00000001']['attention'], 120)
            self.assertEqual(by_track['S_00000003']['flags'], ['processing_failed'])
            self.assertEqual((summary['status'], summary['attention_listed_from']), ('complete', batch.LISTED_FROM))
            self.assertEqual(set(summary['flag_meanings']), set(batch.FLAGS))
            listing = json.loads((root / 'attention.json').read_text(encoding='utf-8'))
            self.assertEqual([row['track'] for row in listing['tracks']], ['S_00000001', 'S_00000003', 'S_00000002'])
            self.assertEqual(listing['rule'], batch.RULE)
            text = (root / 'attention.md').read_text(encoding='utf-8')
            self.assertIn('第一档：很可能有问题（2 条）', text)
            self.assertIn('| S_00000001 | val | 120 | 1 | 95% |', text)
            self.assertIn('| S_00000002 | val | 30 | 0 | — | 没有找到冰体 |', text)
            # Only the reasons change: the exported mask is left alone.
            self.assertEqual((root / 'S_00000001' / record['export']['version'] / 'annotation.json').read_bytes(), before)

    def test_an_unfinished_batch_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / 'batch_summary.json', dict(status='running', items=[]))
            write_json(root / 'run_config.json', dict(previous_batch=None))
            with self.assertRaises(ValueError):
                batch.attention(root)
            with self.assertRaises(ValueError):
                batch.prune(root)


class PruneTests(unittest.TestCase):
    def batch_of_four(self, folder):
        """Two ice bodies nothing speaks against, a ground-only track and a failure."""
        ice, _, _ = radargram(mound=(450, 1150), no_base=(760, 840))
        ground, _, _ = radargram(mound=None)
        records = []
        for track, raw in (('S_00000001', ice), ('S_00000002', ground), ('S_00000004', ice)):
            with patch.object(batch, 'read_rgram_img_from_lbl', return_value=(raw, {})):
                records.append(batch.process_track(track, 'synthetic.lbl', 'val', folder, None))
        with patch.object(batch, 'read_rgram_img_from_lbl', side_effect=OSError('unreadable')):
            records.append(batch.process_track('S_00000003', 'synthetic.lbl', 'train', folder, None))
        root = Path(folder)
        write_json(root / 'run_config.json', dict(previous_batch=None))
        write_json(root / 'batch_summary.json', dict(batch_id='synthetic', status='complete', total=4, mask_kind='icebody',
                                                     items=[batch.manifest_item(r) for r in records]))
        batch.attention(root)
        return root

    def test_listed_and_excluded_tracks_are_deleted_and_stay_on_record(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.batch_of_four(folder)
            for name in ('verification.json', 'training_candidates.json'):
                write_json(root / name, dict(stale=True))
            exclusions = root / 'manual_exclusions.json'
            write_json(exclusions, {'S_00000004': '下边界右端有一个尖角'})

            kept, removed = batch.prune(root, exclusions)

            self.assertEqual([item['track'] for item in kept], ['S_00000001'])
            self.assertEqual(sorted(row['track'] for row in removed), ['S_00000002', 'S_00000003', 'S_00000004'])
            self.assertTrue((root / 'S_00000001' / 'result.json').is_file())
            for track in ('S_00000002', 'S_00000003', 'S_00000004'):
                self.assertFalse((root / track).exists())
            for name in ('attention.md', 'attention.json', 'verification.json', 'training_candidates.json'):
                self.assertFalse((root / name).exists(), name)
            summary = json.loads((root / 'batch_summary.json').read_text(encoding='utf-8'))
            self.assertEqual([item['track'] for item in summary['items']], ['S_00000001'])
            self.assertEqual((summary['total'], summary['processed'], summary['original_total'], summary['removed_count']),
                             (1, 1, 4, 3))
            self.assertEqual(summary['counts'], dict(automatic=1, no_candidate=0, failed=0))
            record = batch.removed_tracks(root)
            self.assertEqual(record['S_00000004']['seen_by_eye'], '下边界右端有一个尖角')
            self.assertEqual(record['S_00000002']['flags'], ['no_ice_body_detected'])
            self.assertEqual(record['S_00000003']['flags'], ['processing_failed'])
            self.assertEqual(len(record['S_00000004']['regions']), 1)
            text = (root / 'removed_tracks.md').read_text(encoding='utf-8')
            self.assertIn('原有 4 条轨迹，剔除 3 条，留下 1 条。', text)
            self.assertIn('| S_00000004 | val |', text)
            self.assertIn('人工看图：下边界右端有一个尖角', text)
            self.assertIn('| 没有找到冰体 | 1 |', text)

            # Doing it again changes nothing, and a pruned batch is not processed any further.
            kept_again, removed_again = batch.prune(root, exclusions)
            self.assertEqual(([item['track'] for item in kept_again], len(removed_again)), (['S_00000001'], 3))
            self.assertEqual(json.loads((root / 'batch_summary.json').read_text(encoding='utf-8'))['original_total'], 4)
            with self.assertRaises(ValueError):
                batch.run(argparse.Namespace(out=root))

    def test_an_interrupted_prune_can_be_repeated(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.batch_of_four(folder)
            # Interrupted after the record was written, before any folder was deleted or the summary rewritten.
            with patch.object(batch.shutil, 'rmtree', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    batch.prune(root)
            self.assertEqual(sorted(batch.removed_tracks(root)), ['S_00000002', 'S_00000003'])
            self.assertEqual(json.loads((root / 'batch_summary.json').read_text(encoding='utf-8'))['total'], 4)
            kept, removed = batch.prune(root)
            self.assertEqual(sorted(item['track'] for item in kept), ['S_00000001', 'S_00000004'])
            self.assertEqual(len(removed), 2)
            self.assertFalse((root / 'S_00000002').exists() or (root / 'S_00000003').exists())

    def test_an_excluded_track_that_is_not_in_the_batch_is_refused_before_anything_is_deleted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.batch_of_four(folder)
            exclusions = root / 'manual_exclusions.json'
            write_json(exclusions, {'S_99999999': 'typo'})
            with self.assertRaises(ValueError):
                batch.prune(root, exclusions)
            self.assertTrue((root / 'S_00000002').exists() and not (root / 'removed_tracks.json').exists())

    def test_an_unchanged_candidate_index_is_left_alone_so_a_frozen_manifest_stays_valid(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'training_candidates.json'
            self.assertTrue(batch.write_unless_same(path, dict(generated_at='first', entries=[dict(track='S_00000001', shape=(3, 4))])))
            before = path.read_bytes()
            self.assertFalse(batch.write_unless_same(path, dict(generated_at='later', entries=[dict(track='S_00000001', shape=[3, 4])])))
            self.assertEqual(path.read_bytes(), before)
            self.assertTrue(batch.write_unless_same(path, dict(generated_at='later', entries=[])))
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), dict(generated_at='later', entries=[]))

    def test_every_source_track_is_either_kept_or_removed(self):
        sources = {'S_00000001': None, 'S_00000002': None, 'S_00000003': None}
        self.assertEqual(batch.coverage_errors(['S_00000001'], {'S_00000002': {}, 'S_00000003': {}}, sources, 1), [])
        self.assertEqual(len(batch.coverage_errors(['S_00000001'], {'S_00000002': {}}, sources, 1)), 1)           # one is missing
        self.assertEqual(len(batch.coverage_errors(['S_00000001', 'S_00000002'], {'S_00000002': {}, 'S_00000003': {}}, sources, 2)), 1)
        self.assertEqual(len(batch.coverage_errors(['S_00000001', 'S_00000002', 'S_00000003'], {}, sources, 2)), 1)   # wrong total
        self.assertEqual(batch.coverage_errors(['S_00000001', 'S_00000002', 'S_00000003'], {}, sources, 3), [])


if __name__ == '__main__':
    unittest.main()
