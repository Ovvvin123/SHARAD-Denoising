"""HTTP API tests on synthetic tracks.

One test reads the real label catalog and split.json; no IMG file is opened.
"""
from __future__ import annotations

import http.client
from html.parser import HTMLParser
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.parse import urljoin, urlparse

from roi_editor.app import ROOT, Store, handler_for
from http.server import ThreadingHTTPServer


def manual_region():
    return {"id": "synthetic-review", "x0": 260, "x1": 1020,
            "top": [[260, 330], [640, 320], [1019, 340]],
            "bottom": [[260, 510], [640, 490], [1019, 520]]}


class LocalApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="roi_editor_api_test_")
        root = Path(cls.temp.name)
        cls.store = Store(root, root / "exports", root / "missing_split.json", fixture=True)
        handler = handler_for(cls.store)

        class QuietHandler(handler):
            def log_message(self, *args):
                pass

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.temp.cleanup()

    def request(self, method, path, body=None, headers=None):
        all_headers = dict(headers or {})
        if body is not None and not isinstance(body, (str, bytes)):
            body = json.dumps(body)
            all_headers.setdefault("Content-Type", "application/json")
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        try:
            connection.request(method, path, body=body, headers=all_headers)
            response = connection.getresponse()
            data = response.read()
            parsed = json.loads(data) if response.getheader("Content-Type", "").startswith("application/json") else data
            return response.status, parsed
        finally:
            connection.close()

    def test_automatic_track_and_png_use_original_dimensions(self):
        status, catalog = self.request("GET", "/api/tracks")
        self.assertEqual(status, 200)
        self.assertTrue(catalog["fixture"])
        self.assertEqual([t["id"] for t in catalog["tracks"]], ["S_00000000"])
        status, track = self.request("GET", "/api/track?track=S_00000000&mode=auto")
        self.assertEqual(status, 200)
        self.assertEqual(track["shape"], [720, 1280])
        self.assertEqual(track["annotation_source"], "automatic")
        self.assertEqual(track["split"], "unknown")
        self.assertTrue(track["regions"])
        status, png = self.request("GET", track["image_url"])
        self.assertEqual(status, 200)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(int.from_bytes(png[16:20], "big"), 1280)
        self.assertEqual(int.from_bytes(png[20:24], "big"), 720)

    def test_html_entrypoint_references_served_scripts_and_stylesheets(self):
        class AssetParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.assets = []

            def handle_starttag(self, tag, attrs):
                values = dict(attrs)
                if tag == "script" and values.get("src"):
                    self.assets.append((values["src"], "application/javascript"))
                if tag == "link" and "stylesheet" in values.get("rel", "").split() and values.get("href"):
                    self.assets.append((values["href"], "text/css"))

        def get_resource(path):
            connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
            try:
                connection.request("GET", path)
                response = connection.getresponse()
                return response.status, response.getheader("Content-Type", "").split(";")[0], response.read()
            finally:
                connection.close()

        status, content_type, html = get_resource("/")
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "text/html")
        parser = AssetParser()
        parser.feed(html.decode("utf-8"))
        self.assertEqual({kind for _, kind in parser.assets}, {"application/javascript", "text/css"})
        for reference, expected_type in parser.assets:
            with self.subTest(reference=reference):
                resolved = urlparse(urljoin("/", reference))
                self.assertFalse(resolved.netloc, "The local editor must serve its own assets")
                path = resolved.path + ("?" + resolved.query if resolved.query else "")
                asset_status, asset_type, content = get_resource(path)
                self.assertEqual(asset_status, 200)
                self.assertEqual(asset_type, expected_type)
                self.assertTrue(content.strip())

    def test_save_reload_preserves_geometry_and_ignores_browser_split(self):
        body = dict(track="S_00000000", regions=[manual_region()], reviewed=True,
                    source_split="train", split="train", context_padding=16,
                    background_weight=0.0, notes="Synthetic fixture review only")
        status, result = self.request("POST", "/api/save", body)
        self.assertEqual(status, 200, result)
        metadata = json.loads((Path(result["output_dir"]) / "annotation.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["source_split"], "unknown")
        self.assertTrue(metadata["detector"]["synthetic_fixture"])
        status, reloaded = self.request("GET", "/api/track?track=S_00000000")
        self.assertEqual(status, 200)
        self.assertEqual(reloaded["annotation_source"], "saved")
        self.assertEqual(reloaded["latest_version"], result["version"])
        self.assertEqual(reloaded["regions"], body["regions"])
        self.assertEqual(reloaded["context_padding"], 16)
        self.assertEqual(reloaded["background_weight"], 0.0)
        self.assertEqual(reloaded["notes"], body["notes"])
        _, catalog = self.request("GET", "/api/tracks")
        self.assertTrue(catalog["tracks"][0]["reviewed"])
        # a new proposal must not overwrite the saved review
        status, automatic = self.request("GET", "/api/track?track=S_00000000&mode=auto")
        self.assertEqual(status, 200)
        self.assertEqual(automatic["annotation_source"], "automatic")
        self.assertEqual(automatic["latest_version"], result["version"])
        self.assertTrue((Path(result["output_dir"]) / "annotation.json").is_file())

    def test_unreviewed_or_invalid_requests_never_export(self):
        before = set(self.store.output_root.rglob("annotation.json"))
        for body in (
            dict(track="S_00000000", regions=[manual_region()], reviewed=False),
            dict(track="S_00000000", regions=[manual_region()]),
            dict(track="S_00000000", regions=[manual_region()], reviewed="true"),
            dict(track="S_99999999", regions=[manual_region()], reviewed=True),
            dict(track="../outside", regions=[manual_region()], reviewed=True),
            dict(track="S_00000000", regions=[], reviewed=True),
            [],
        ):
            with self.subTest(body=body):
                status, result = self.request("POST", "/api/save", body)
                self.assertEqual(status, 400, result)
                self.assertIn("error", result)
        self.assertEqual(set(self.store.output_root.rglob("annotation.json")), before)

    def test_http_rejects_cross_site_and_bad_host(self):
        body = dict(track="S_00000000", regions=[manual_region()], reviewed=True)
        before = set(self.store.output_root.rglob("annotation.json"))
        for headers in (
            {"Origin": "https://unrelated.invalid"},
            {"Origin": "null"},
            {"Host": f"unrelated.invalid:{self.server.server_port}"},
        ):
            with self.subTest(headers=headers):
                self.assertEqual(self.request("POST", "/api/save", body, headers)[0], 403)
                self.assertEqual(self.request("GET", "/api/tracks", headers=headers)[0], 403)
        self.assertEqual(set(self.store.output_root.rglob("annotation.json")), before)
        local = {"Origin": f"http://127.0.0.1:{self.server.server_port}"}
        self.assertEqual(self.request("GET", "/api/health", headers=local)[0], 200)

    def test_http_errors_do_not_expose_arbitrary_files(self):
        for path in ("/../data_process.py", "/static/../../data_process.py", "/api/unknown"):
            with self.subTest(path=path):
                self.assertEqual(self.request("GET", path)[0], 404)
        for path in ("/api/track", "/api/track?track=S_99999999", "/api/image?track=..%2Fdata_process"):
            with self.subTest(path=path):
                self.assertEqual(self.request("GET", path)[0], 400)
        self.assertEqual(self.request("POST", "/api/save", "{}", {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("POST", "/api/save", "{bad json", {"Content-Type": "application/json"})[0], 400)
        self.assertEqual(self.request("POST", "/api/unknown", {})[0], 404)


class CatalogTests(unittest.TestCase):
    def test_actual_label_ids_and_official_split_agree_without_loading_radar(self):
        data_root = ROOT / "rgram"
        split_path = ROOT / "runs/sharad_v2_20260924_160/split.json"
        if not data_root.is_dir() or not split_path.is_file():
            self.skipTest("Local radar corpus and official split are not installed")
        with tempfile.TemporaryDirectory(prefix="roi_editor_catalog_test_") as temp:
            store = Store(data_root, Path(temp) / "unused", split_path)
            catalog = store.catalog()
            by_id = {track["id"]: track for track in catalog["tracks"]}
            labels = list(data_root.glob("*.lbl"))
            self.assertEqual(len(by_id), len(labels))
            self.assertEqual(len(by_id), 3166)
            self.assertEqual(catalog["default_track"], "S_01602001")
            split = json.loads(split_path.read_text(encoding="utf-8"))["files"]
            for group, files in split.items():
                for filename in files:
                    ident = Path(filename).stem.removesuffix("_dataset")
                    self.assertEqual(by_id[ident]["split"], group)
            self.assertEqual(len(store.cache), 0)
            self.assertFalse(store.output_root.exists())


if __name__ == "__main__":
    unittest.main()
