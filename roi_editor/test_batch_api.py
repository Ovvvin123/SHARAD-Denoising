"""Gallery and editor tests on temporary synthetic data."""
from __future__ import annotations

import http.client
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer

from PIL import Image

from roi_editor.app import Store, handler_for


TRACK = 'S_00000000'


def candidate():
    return dict(id='connected', x0=300, x1=900,
                top=[[300, 410], [899, 420]], bottom=[[300, 590], [899, 600]])


class BatchApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='roi_batch_api_')
        self.root = Path(self.temp.name)
        self.batch = self.root / 'batch'
        self.manual = self.root / 'manual'
        self.store = Store(self.root, self.manual, self.root / 'missing_split.json',
                           fixture=True, batch_root=self.batch)
        handler = handler_for(self.store)

        class QuietHandler(handler):
            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), QuietHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.write_batch()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.temp.cleanup()

    def write_batch(self, status='automatic'):
        directory = self.batch / TRACK
        directory.mkdir(parents=True, exist_ok=True)
        regions = [candidate()] if status == 'automatic' else []
        proposal = dict(regions=regions, surface=[[0, 400], [1279, 400]],
                        view_bbox=[0, 280, 1280, 700], review_reasons=['continuous_icecap_prior'],
                        detector=dict(name='batch_fixture_detector', synthetic_fixture=True))
        export = None
        if regions:
            folder = directory / 'version_fixture'
            folder.mkdir(exist_ok=True)
            annotation = dict(track=TRACK, regions=regions, version='version_fixture',
                              source_split='unknown', annotation_status='automatic_unreviewed',
                              reviewed=False, context_padding=27, background_weight=.2,
                              notes='Generated synthetic fixture', detector=proposal['detector'])
            (folder / 'annotation.json').write_text(json.dumps(annotation), encoding='utf-8')
            export = dict(version='version_fixture', output_dir=str(folder))
        record = dict(track=TRACK, status=status, shape=[720, 1280], source_split='unknown',
                      proposal=proposal, export=export)
        (directory / 'result.json').write_text(json.dumps(record), encoding='utf-8')
        image = Image.new('RGB', (100, 50), '#115533')
        for name in ('thumb.jpg', 'overview.jpg'):
            image.save(directory / name)
        summary = dict(batch_id='synthetic-batch', status='complete', total=1, processed=1,
                       counts=dict(automatic=int(status == 'automatic'), no_candidate=int(status == 'no_candidate'), failed=0),
                       updated_at='2026-11-11T00:00:00Z', output_root=str(self.batch),
                       items=[dict(track=TRACK, split='unknown', status=status, candidate_count=2,
                                   connected_gap_columns=100, largest_gap_columns=100, flags=[],
                                   thumbnail_url=f'/api/batch-image?track={TRACK}&kind=thumb',
                                   preview_url=f'/api/batch-image?track={TRACK}&kind=preview',
                                   editor_url=f'/?track={TRACK}')])
        (self.batch / 'batch_summary.json').write_text(json.dumps(summary), encoding='utf-8')
        return record

    def request(self, method, path, body=None):
        headers = {}
        if body is not None:
            body = json.dumps(body)
            headers['Content-Type'] = 'application/json'
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=30)
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            data = response.read()
            kind = response.getheader('Content-Type', '').split(';')[0]
            return response.status, json.loads(data) if kind == 'application/json' else data, kind
        finally:
            connection.close()

    def test_batch_annotation_opens_as_unreviewed_with_exact_exported_geometry(self):
        status, data, _ = self.request('GET', f'/api/track?track={TRACK}')
        self.assertEqual(status, 200)
        self.assertEqual(data['annotation_source'], 'batch_automatic')
        self.assertEqual(data['annotation_status'], 'automatic_unreviewed')
        self.assertFalse(data['reviewed'])
        self.assertEqual(data['regions'], [candidate()])
        self.assertEqual(data['context_padding'], 27)
        self.assertEqual(data['background_weight'], .2)
        self.assertEqual(data['latest_version'], 'version_fixture')
        self.assertFalse(self.manual.exists())
        _, catalog, _ = self.request('GET', '/api/tracks')
        self.assertFalse(catalog['tracks'][0]['reviewed'])

    def test_human_save_wins_over_batch_and_retains_batch_provenance(self):
        self.request('GET', f'/api/track?track={TRACK}')
        changed = candidate()
        changed['bottom'] = [[300, 610], [899, 620]]
        body = dict(track=TRACK, regions=[changed], reviewed=True, notes='Synthetic manual correction',
                    context_padding=10, background_weight=0.0, source_split='train')
        status, saved, _ = self.request('POST', '/api/save', body)
        self.assertEqual(status, 200, saved)
        metadata = json.loads((Path(saved['output_dir']) / 'annotation.json').read_text(encoding='utf-8'))
        self.assertEqual(metadata['detector']['name'], 'batch_fixture_detector')
        self.assertEqual(metadata['source_split'], 'unknown')
        _, data, _ = self.request('GET', f'/api/track?track={TRACK}')
        self.assertEqual(data['annotation_source'], 'saved')
        self.assertTrue(data['reviewed'])
        self.assertEqual(data['regions'], [changed])
        _, summary, _ = self.request('GET', '/api/batch')
        self.assertTrue(summary['items'][0]['reviewed'])
        self.assertEqual(summary['items'][0]['status'], 'automatic')
        # regenerating ignores both saved sources and leaves them unchanged
        _, fresh, _ = self.request('GET', f'/api/track?track={TRACK}&mode=auto')
        self.assertEqual(fresh['annotation_source'], 'automatic')
        self.assertFalse(fresh['reviewed'])
        self.assertTrue((Path(saved['output_dir']) / 'annotation.json').exists())

    def test_no_candidate_batch_remains_empty_and_editable(self):
        self.write_batch('no_candidate')
        status, data, _ = self.request('GET', f'/api/track?track={TRACK}')
        self.assertEqual(status, 200)
        self.assertEqual(data['annotation_source'], 'batch_automatic')
        self.assertEqual(data['regions'], [])
        self.assertFalse(data['reviewed'])
        self.assertTrue(data['surface'])

    def test_gallery_entrypoint_assets_and_manifest_images_are_available(self):
        class Assets(HTMLParser):
            def __init__(self):
                super().__init__()
                self.refs = []

            def handle_starttag(self, tag, attrs):
                values = dict(attrs)
                if tag == 'script' and values.get('src'):
                    self.refs.append((values['src'], 'application/javascript'))
                if tag == 'link' and values.get('rel') == 'stylesheet':
                    self.refs.append((values['href'], 'text/css'))

        status, content, kind = self.request('GET', '/gallery')
        self.assertEqual((status, kind), (200, 'text/html'))
        assets = Assets()
        assets.feed(content.decode('utf-8'))
        self.assertTrue(assets.refs)
        for reference, expected_type in assets.refs:
            self.assertTrue(reference.startswith('/'))
            code, resource, resource_type = self.request('GET', reference)
            self.assertEqual((code, resource_type), (200, expected_type))
            self.assertTrue(resource)
        _, summary, _ = self.request('GET', '/api/batch')
        self.assertEqual(summary['processed'], 1)
        self.assertFalse(summary['items'][0]['reviewed'])
        for key in ('thumbnail_url', 'preview_url'):
            code, image, kind = self.request('GET', summary['items'][0][key])
            self.assertEqual((code, kind), (200, 'image/jpeg'))
            self.assertEqual(Image.open(io.BytesIO(image)).size, (100, 50))

    def test_batch_preview_and_annotation_paths_cannot_escape_track_directory(self):
        for path in (
            '/api/batch-image?track=..%2Foutside&kind=thumb',
            f'/api/batch-image?track={TRACK}&kind=..%2Fannotation',
            '/api/batch-image?track=S_99999999&kind=preview',
        ):
            self.assertEqual(self.request('GET', path)[0], 400)
        record = self.write_batch()
        record['export']['version'] = '../outside'
        (self.batch / TRACK / 'result.json').write_text(json.dumps(record), encoding='utf-8')
        self.assertEqual(self.request('GET', f'/api/track?track={TRACK}')[0], 400)

    def test_nonreviewed_file_in_manual_directory_cannot_override_batch(self):
        folder = self.manual / TRACK / '9999_fake_version'
        folder.mkdir(parents=True)
        annotation = dict(track=TRACK, version='9999_fake_version', regions=[],
                          reviewed=False, annotation_status='automatic_unreviewed')
        (folder / 'annotation.json').write_text(json.dumps(annotation), encoding='utf-8')
        _, data, _ = self.request('GET', f'/api/track?track={TRACK}')
        self.assertEqual(data['annotation_source'], 'batch_automatic')
        _, summary, _ = self.request('GET', '/api/batch')
        self.assertFalse(summary['items'][0]['reviewed'])

    def test_store_without_batch_root_reports_not_started(self):
        store = Store(self.root, self.manual, self.root / 'missing.json', fixture=True)
        self.assertEqual(store.batch_summary()['status'], 'not_started')
        self.assertEqual(store.batch_summary()['items'], [])


if __name__ == '__main__':
    unittest.main()
