"""Geometry and metadata tests for ROI exports, on small synthetic images.

Run: python -m unittest roi_editor.test_export -v
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from roi_editor.export import export_annotation, validate_regions


def example_region():
    return {
        "id": "region-1",
        "x0": 3,
        "x1": 10,
        "top": [[3, 2.2], [6, 3.2], [9, 2.2]],
        "bottom": [[3, 8.1], [9, 8.1]],
    }


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="roi_editor_export_test_")
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.raw = (np.arange(12 * 16, dtype=np.float32).reshape(12, 16) - 120) / 7
        self.raw[4, 4] = np.nan
        self.raw[5, 5] = np.inf
        self.raw[6, 6] = -np.inf
        self.raw[2, 1] = np.nan

    def save(self, **overrides):
        args = dict(
            raw=self.raw,
            track="S_00000001",
            source_split="test",
            source_lbl="synthetic_fixture.lbl",
            regions=[example_region()],
            output_root=self.out,
            context_padding=2,
            background_weight=0.1,
            notes="Synthetic QA fixture; not a radar annotation.",
            detector={"provenance": "synthetic_test_only"},
            reviewed=True,
        )
        args.update(overrides)
        return export_annotation(**args)

    def test_crop_preserves_observation_and_masks_follow_original_coordinates(self):
        result = self.save()
        folder = Path(result["output_dir"])
        with np.load(folder / "region_001.npz", allow_pickle=False) as data:
            x0, y0, x1, y1 = map(int, data["bbox_xyxy_exclusive"])
            crop = self.raw[y0:y1, x0:x1]
            self.assertTrue(np.array_equal(data["input_raw"], crop, equal_nan=True))
            self.assertEqual(data["input_raw"].dtype, self.raw.dtype)
            self.assertTrue(np.array_equal(data["valid_mask"], np.isfinite(crop)))
            # membership computed directly in global coordinates, without the crop code
            xx = np.arange(x0, x1)
            yy = np.arange(y0, y1)[:, None]
            top = np.interp(xx, [3, 6, 9], [2.2, 3.2, 2.2])
            bottom = np.full(xx.shape, 8.1)
            expected_roi = (
                (xx[None, :] >= 3)
                & (xx[None, :] < 10)
                & (yy >= top[None, :])
                & (yy < bottom[None, :])
                & np.isfinite(crop)
            )
            self.assertTrue(np.array_equal(data["roi_mask"], expected_roi))
            expected_weight = np.zeros(crop.shape, np.float32)
            expected_weight[np.isfinite(crop)] = 0.1
            expected_weight[expected_roi] = 1.0
            np.testing.assert_array_equal(data["loss_weight"], expected_weight)
            self.assertFalse(np.any(data["roi_mask"] & ~data["valid_mask"]))
            self.assertTrue(np.any(data["input_raw"][expected_roi] < 0))
            context = data["valid_mask"] & ~data["roi_mask"]
            self.assertTrue(context.any())
            self.assertTrue(np.any(data["input_raw"][context] != 0))
            np.testing.assert_array_equal(data["original_shape"], self.raw.shape)
            np.testing.assert_array_equal(data["region_x_range_exclusive"], [3, 10])
            self.assertEqual(str(data["source_track"]), "S_00000001")
            self.assertEqual(str(data["source_split"]), "test")
            self.assertNotIn("clean", data.files)
            self.assertNotIn("target_clean", data.files)
            region_columns = np.arange(3, 10)
            np.testing.assert_array_equal(
                data["top_row_original"],
                np.ceil(np.interp(region_columns, [3, 6, 9], [2.2, 3.2, 2.2])),
            )
            np.testing.assert_array_equal(data["bottom_row_original"], np.full(7, 9))

    def test_multiple_regions_and_context_clipped_at_image_edges(self):
        first = {"id": "edge-left", "x0": 0, "x1": 3,
                 "top": [[0, 0], [2, 0]], "bottom": [[0, 4], [2, 4]]}
        second = {"id": "edge-right", "x0": 13, "x1": 16,
                  "top": [[13, 9], [15, 9]], "bottom": [[13, 12], [15, 12]]}
        result = self.save(regions=[first, second], context_padding=100)
        folder = Path(result["output_dir"])
        for i, spec in enumerate((first, second), 1):
            with np.load(folder / f"region_{i:03d}.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["bbox_xyxy_exclusive"], [0, 0, 16, 12])
                np.testing.assert_array_equal(data["region_x_range_exclusive"], [spec["x0"], spec["x1"]])
                self.assertTrue(np.array_equal(data["input_raw"], self.raw, equal_nan=True))
                self.assertFalse(data["roi_mask"][:, :spec["x0"]].any())
                self.assertFalse(data["roi_mask"][:, spec["x1"]:].any())

    def test_saves_new_version_and_restorable_boundaries(self):
        first = self.save()
        first_meta_path = Path(first["output_dir"]) / "annotation.json"
        original_text = first_meta_path.read_text(encoding="utf-8")
        first_meta = json.loads(original_text)
        second = self.save(notes="Second synthetic review")
        self.assertNotEqual(first["version"], second["version"])
        self.assertNotEqual(first["output_dir"], second["output_dir"])
        self.assertEqual(first_meta_path.read_text(encoding="utf-8"), original_text)
        self.assertEqual(first_meta["regions"], validate_regions([example_region()], self.raw.shape))
        self.assertEqual(first_meta["source_split"], "test")
        self.assertFalse(first_meta["ground_truth_available"])
        self.assertFalse(first_meta["current_loader_drop_in_compatible"])
        self.assertIn("annotation.json", [Path(p).name for p in first["files"]])

    def test_save_requires_explicit_review(self):
        for value in (False, None, "true", 1):
            with self.subTest(reviewed=value):
                with self.assertRaises(ValueError):
                    self.save(reviewed=value)
        self.assertFalse(list(self.out.rglob("*.npz")))

    def test_rejects_invalid_export_settings_and_track_path(self):
        for change in (
            {"background_weight": -0.1}, {"background_weight": 1.1},
            {"background_weight": float("nan")}, {"background_weight": float("inf")},
            {"context_padding": -1}, {"context_padding": 1.5},
            {"track": "../outside"}, {"track": "S_00000001/../../outside"},
            {"track": "C:\\outside"}, {"regions": []},
        ):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    self.save(**change)

    def test_zero_background_weight_keeps_valid_observations(self):
        result = self.save(background_weight=0.0)
        with np.load(Path(result["output_dir"]) / "region_001.npz", allow_pickle=False) as data:
            context = data["valid_mask"] & ~data["roi_mask"]
            self.assertTrue(context.any())
            self.assertTrue(np.any(data["input_raw"][context] != 0))
            self.assertFalse(data["loss_weight"][context].any())
            self.assertTrue(np.all(data["loss_weight"][data["roi_mask"]] == 1))

    def test_failed_second_region_does_not_publish_partial_annotation(self):
        first = self.save()
        existing = Path(first["output_dir"])
        before = (existing / "annotation.json").read_bytes()
        raw = self.raw.copy()
        raw[9:12, 13:16] = np.nan
        invalid_region = {"id": "invalid-only", "x0": 13, "x1": 16,
                          "top": [[13, 9], [15, 9]], "bottom": [[13, 12], [15, 12]]}
        with self.assertRaises(ValueError):
            self.save(raw=raw, regions=[example_region(), invalid_region])
        self.assertEqual((existing / "annotation.json").read_bytes(), before)
        self.assertEqual(list((self.out / "S_00000001").iterdir()), [existing])


class RegionValidationTests(unittest.TestCase):
    def test_accepts_ordinary_geometry(self):
        regions = validate_regions([example_region()], (12, 16))
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["x0"], 3)
        self.assertEqual(regions[0]["x1"], 10)

    def test_rejects_nonfinite_out_of_bounds_or_incomplete_geometry(self):
        for key, value in (
            ("x0", -1), ("x0", 3.5), ("x1", 17), ("x1", 3),
            ("top", [[3, float("nan")], [9, 2]]),
            ("top", [[3, float("inf")], [9, 2]]),
            ("top", [[3, -1], [9, 2]]),
            ("bottom", [[3, 13], [9, 8]]),
            ("top", [[4, 2], [9, 2]]),
            ("top", [[3, 2], [8, 2]]),
            ("top", [[3, 2], [3, 3], [9, 2]]),
            ("bottom", [[3, 8]]),
        ):
            region = example_region()
            region[key] = value
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError):
                    validate_regions([region], (12, 16))

    def test_rejects_crossing_between_different_control_point_sets(self):
        region = example_region()
        region["top"] = [[3, 4], [9, 4]]
        region["bottom"] = [[3, 8], [6, 3], [9, 8]]
        with self.assertRaises(ValueError):
            validate_regions([region], (12, 16))

    def test_rejects_subpixel_band_with_no_selected_pixel(self):
        region = example_region()
        region["top"] = [[3, 2.2], [9, 2.2]]
        region["bottom"] = [[3, 2.8], [9, 2.8]]
        with self.assertRaises(ValueError):
            validate_regions([region], (12, 16))

    def test_does_not_mutate_submitted_geometry(self):
        region = example_region()
        before = deepcopy(region)
        validate_regions([region], (12, 16))
        self.assertEqual(region, before)


if __name__ == "__main__":
    unittest.main()
