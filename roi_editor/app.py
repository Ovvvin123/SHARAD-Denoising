"""Local ROI editor. Run `python -m roi_editor.app` and open http://127.0.0.1:8765."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import io
import json
from pathlib import Path
import re
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from data_process import read_rgram_img_from_lbl
from roi_editor.connected import propose_connected
from roi_editor.export import check_track, display_image, export_annotation, validate_regions

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"


class Store:
    def __init__(self, data_root, output_root, split_path, fixture=False, batch_root=None):
        self.data_root = Path(data_root).resolve()
        self.output_root = Path(output_root).resolve()
        self.batch_root = Path(batch_root).resolve() if batch_root is not None else None
        self.fixture = fixture
        self.lock = threading.RLock()
        self.cache = OrderedDict()
        self.splits = {}
        if Path(split_path).exists():
            data = json.loads(Path(split_path).read_text(encoding="utf-8"))
            for group, names in data.get("files", {}).items():
                for name in names:
                    track = Path(name).stem.removesuffix("_dataset").upper()
                    if track in self.splits and self.splits[track] != group:
                        raise ValueError(f"Split overlap: {track}")
                    self.splits[track] = group
        self.sources = {}
        if fixture:
            # synthetic track for trying out the UI and the export
            self.sources["S_00000000"] = self.data_root / "synthetic_ui_fixture.lbl"
            self.splits["S_00000000"] = "unknown"
        else:
            for lbl in self.data_root.iterdir():
                if lbl.name.lower().endswith("_rgram.lbl"):
                    track = lbl.name[:-10].upper()
                    try:
                        check_track(track)
                    except ValueError:
                        continue
                    self.sources[track] = lbl
        if not self.sources:
            raise ValueError(f"No radar labels found in {self.data_root}")

    def known(self, track):
        check_track(track)
        if track not in self.sources:
            raise ValueError("此轨迹不在本地数据目录中")
        return track

    def latest(self, track):
        parent = self.output_root / self.known(track)
        if parent.exists():
            for path in sorted(parent.glob("*/annotation.json"), reverse=True):
                if not path.parent.name.startswith("."):
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if data.get('reviewed') is True and data.get('annotation_status') == 'human_reviewed':
                        return data
        return None

    def reviewed_tracks(self):
        reviewed = set()
        if self.output_root.exists():
            for path in self.output_root.glob("S_*/*/annotation.json"):
                if not path.parent.name.startswith("."):
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if data.get('reviewed') is True and data.get('annotation_status') == 'human_reviewed':
                        reviewed.add(path.parent.parent.name)
        return reviewed

    def catalog(self):
        reviewed = self.reviewed_tracks()
        tracks = [dict(id=track, split=self.splits.get(track, "unknown"), reviewed=track in reviewed)
                  for track in sorted(self.sources)]
        default = "S_01602001" if "S_01602001" in self.sources else tracks[0]['id']
        return dict(tracks=tracks, default_track=default, output_root=str(self.output_root), fixture=self.fixture)

    def batch_record(self, track):
        self.known(track)
        if self.batch_root is None:
            return None
        path = self.batch_root / track / 'result.json'
        if not path.is_file():
            return None
        record = json.loads(path.read_text(encoding='utf-8'))
        if record.get('track') != track or record.get('status') not in ('automatic', 'no_candidate'):
            return None
        return record

    def batch_annotation(self, track, record):
        exported = record.get('export')
        if not exported:
            return None
        version = exported.get('version', '')
        if not isinstance(version, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,120}', version):
            raise ValueError('自动结果版本编号无效')
        # the version has to resolve to a folder inside the batch root
        parent = (self.batch_root / track).resolve()
        path = (parent / version / 'annotation.json').resolve()
        if not path.is_relative_to(parent):
            raise ValueError('自动结果路径无效')
        if not path.exists():
            return None
        annotation = json.loads(path.read_text(encoding='utf-8'))
        if annotation.get('track') != track:
            raise ValueError('自动结果的轨迹编号不一致')
        return annotation

    def batch_summary(self):
        path = self.batch_root / 'batch_summary.json' if self.batch_root else None
        if path is None or not path.is_file():
            return dict(batch_id=None, status='not_started', total=0, processed=0,
                        counts=dict(automatic=0, no_candidate=0, failed=0), updated_at=None,
                        output_root=str(self.batch_root) if self.batch_root else None, items=[])
        summary = json.loads(path.read_text(encoding='utf-8'))
        reviewed = self.reviewed_tracks()
        for item in summary.get('items', []):
            item['reviewed'] = item.get('track') in reviewed
        return summary

    def batch_image(self, track, kind):
        self.known(track)
        if kind not in ('thumb', 'preview'):
            raise ValueError('无效的预览类型')
        if self.batch_root is None:
            raise FileNotFoundError('还没有批处理预览')
        name = 'thumb.jpg' if kind == 'thumb' else 'overview.jpg'
        return (self.batch_root / track / name).read_bytes()

    def load(self, track):
        self.known(track)
        with self.lock:
            if track in self.cache:
                self.cache.move_to_end(track)
                return self.cache[track]
            if self.fixture:
                y, x = np.mgrid[:720, :1280]
                rng = np.random.default_rng(20261111)
                raw = rng.gamma(3, .03, (720, 1280)).astype(np.float32)
                surface = 400 + 20*np.sin(x/140)
                raw += (2*np.exp(-((y-surface)/3)**2)).astype(np.float32)
                for d in (40, 80, 125, 180):
                    raw += ((.4-d/900)*np.exp(-((y-surface-d)/2)**2)*(x>260)*(x<1020)).astype(np.float32)
                raw[440:455, 650:660] = np.nan
            else:
                raw, _ = read_rgram_img_from_lbl(self.sources[track])
            entry = dict(raw=raw, proposal=None, png=None)
            self.cache[track] = entry
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
            return entry

    def proposal(self, entry):
        with self.lock:
            if entry['proposal'] is None:
                try:
                    entry['proposal'] = propose_connected(entry['raw'])
                except ValueError as error:
                    h, w = entry['raw'].shape
                    entry['proposal'] = dict(regions=[], surface=[], view_bbox=[0, h//2, w, h],
                        review_reasons=["automatic_detection_unavailable", str(error)],
                        detector=dict(status="failed", reason=str(error)))
            return entry['proposal']

    def track(self, track, automatic=False):
        entry = self.load(track)
        latest = self.latest(track)
        saved = latest if latest and not automatic else None
        batch = self.batch_record(track) if not automatic else None
        proposal = batch['proposal'] if batch else self.proposal(entry)
        if batch and list(batch['shape']) != list(entry['raw'].shape):
            raise ValueError('自动结果尺寸与当前原始数据不一致，请重新处理此轨迹')
        batch_annotation = self.batch_annotation(track, batch) if batch else None
        annotation = saved or batch_annotation
        regions = annotation['regions'] if annotation else proposal['regions']
        if regions:
            regions = validate_regions(regions, entry['raw'].shape)
        entry['active_detector'] = annotation.get('detector') if annotation else proposal['detector']
        if entry['active_detector'] is None:
            entry['active_detector'] = proposal['detector']
        view = proposal['view_bbox']
        if saved and regions:
            h, w = entry['raw'].shape
            tops = [p[1] for r in regions for p in r['top']]
            bottoms = [p[1] for r in regions for p in r['bottom']]
            view = [0, max(0, int(min(tops))-100), w, min(h, int(max(bottoms))+120)]
        return dict(track=track, shape=list(entry['raw'].shape), split=self.splits.get(track, 'unknown'),
            regions=regions, surface=proposal['surface'], view_bbox=view,
            image_url=f"/api/image?track={track}", review_reasons=proposal['review_reasons'],
            annotation_source="saved" if saved else "batch_automatic" if batch else "automatic",
            annotation_status="human_reviewed" if saved else "automatic_unreviewed",
            reviewed=bool(saved), latest_version=latest['version'] if latest else batch_annotation['version'] if batch_annotation else None,
            output_dir=str(self.output_root / track), notes=annotation.get('notes', '') if annotation else '',
            context_padding=annotation.get('context_padding', 32) if annotation else 32,
            background_weight=annotation.get('background_weight', .1) if annotation else .1,
            fixture=self.fixture)

    def image(self, track):
        entry = self.load(track)
        with self.lock:
            if entry['png'] is None:
                buf = io.BytesIO()
                display_image(entry['raw']).save(buf, format="PNG")
                entry['png'] = buf.getvalue()
            return entry['png']

    def save(self, body):
        if not isinstance(body, dict):
            raise ValueError("请求内容必须是 JSON 对象")
        track = self.known(body.get('track'))
        entry = self.load(track)
        provenance = entry.get('active_detector')
        if provenance is None:
            batch = self.batch_record(track)
            provenance = batch['proposal']['detector'] if batch else self.proposal(entry)['detector']
        detector = dict(provenance)
        detector['synthetic_fixture'] = self.fixture
        # the split comes from split.json, not from the request
        return export_annotation(entry['raw'], track, self.splits.get(track, 'unknown'),
            self.sources[track], body.get('regions'), self.output_root,
            context_padding=body.get('context_padding', 32), background_weight=body.get('background_weight', .1),
            notes=body.get('notes', ''), detector=detector, reviewed=body.get('reviewed', False))


def handler_for(store):
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, content, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'self'")
            self.end_headers()
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def json(self, body, status=200):
            self.send_bytes(json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8'), 'application/json; charset=utf-8', status)

        def local_request(self):
            host = self.headers.get('Host', '')
            if host not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"):
                self.json(dict(error="只接受本机访问"), 403)
                return False
            origin = self.headers.get('Origin')
            if origin and origin not in (f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"):
                self.json(dict(error="不接受跨站请求"), 403)
                return False
            return True

        def do_GET(self):
            if not self.local_request():
                return
            url = urlparse(self.path)
            query = parse_qs(url.query)
            track = query.get('track', [''])[0]
            try:
                if url.path == '/api/tracks':
                    self.json(store.catalog())
                elif url.path == '/api/track':
                    self.json(store.track(track, query.get('mode', [''])[0] == 'auto'))
                elif url.path == '/api/image':
                    self.send_bytes(store.image(track), 'image/png')
                elif url.path == '/api/batch':
                    self.json(store.batch_summary())
                elif url.path == '/api/batch-image':
                    self.send_bytes(store.batch_image(track, query.get('kind', ['thumb'])[0]), 'image/jpeg')
                elif url.path == '/api/health':
                    self.json(dict(status='ok', service='radar-roi-editor', version=2, fixture=store.fixture))
                elif url.path in ('/', '/index.html', '/app.js', '/style.css', '/gallery', '/gallery.html', '/gallery.js', '/gallery.css'):
                    name = 'index.html' if url.path == '/' else 'gallery.html' if url.path == '/gallery' else url.path.lstrip('/')
                    path = STATIC / name
                    mime = {'.html': 'text/html', '.js': 'application/javascript', '.css': 'text/css'}[path.suffix]
                    self.send_bytes(path.read_bytes(), mime + '; charset=utf-8')
                else:
                    self.json(dict(error="找不到此页面"), 404)
            except (ValueError, KeyError, TypeError) as error:
                self.json(dict(error=str(error)), 400)
            except FileNotFoundError:
                self.json(dict(error="还没有此预览或文件"), 404)
            except Exception:
                traceback.print_exc()
                self.json(dict(error="读取失败，请查看服务日志"), 500)

        def do_POST(self):
            if not self.local_request():
                return
            if urlparse(self.path).path != '/api/save':
                self.json(dict(error="找不到此接口"), 404)
                return
            if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                self.json(dict(error="需要 JSON 请求"), 415)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 2_000_000:
                    raise ValueError("请求大小不正确")
                body = json.loads(self.rfile.read(length))
                self.json(store.save(body))
            except (ValueError, KeyError, TypeError) as error:
                self.json(dict(error=str(error)), 400)
            except Exception:
                traceback.print_exc()
                self.json(dict(error="保存失败，请查看服务日志；已有版本保持不变"), 500)

        def log_message(self, fmt, *args):
            print(f"[{self.log_date_time_string()}] {fmt % args}", flush=True)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'rgram')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs/roi_annotations')
    parser.add_argument('--split', type=Path, default=ROOT / 'runs/sharad_v2_20260924_160/split.json')
    parser.add_argument('--batch-root', type=Path, default=ROOT / 'outputs/roi_connected_batch_20261111')
    parser.add_argument('--fixture', action='store_true', help='Synthetic UI QA only; exports use a separate directory')
    args = parser.parse_args()
    if args.fixture:
        args.output_root = ROOT / 'outputs/roi_editor_qa/synthetic_annotations'
        args.batch_root = None
    store = Store(args.data_root, args.output_root, args.split, fixture=args.fixture, batch_root=args.batch_root)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(store))
    print(f"Radar ROI editor: http://127.0.0.1:{args.port}", flush=True)
    print(f"Output: {store.output_root}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
