# roi_editor

Tools for selecting the part of a SHARAD radargram that contains layered ice: an automatic
mask proposal, a batch runner for all tracks, and a small local web app to browse the
results and edit boundaries by hand.

The masks only say where training patches are taken from. They are not labels of clean
reflections, and the automatic ones have not been checked against manual picks.

Dependencies: NumPy, SciPy, Pillow. The web app uses the Python standard library and plain
JavaScript, with no build step. Run all commands from the repository root. Radargrams are
read from `rgram/`.

## Ice-body mask

`icebody.py` proposes, for each track, the region from the surface down to the base of the
ice, over ice columns only. Ground on either side, the diffuse return below the base and
everything above the surface echo are left out.

1. **Surface.** Taken from the tracker in `detection_core.py` and interpolated across
   columns without data.
2. **Ice columns.** A column belongs to an ice body when the samples below its surface
   are clearly above the noise level and contain at least one further interface. A return
   that only fades with depth is ground. Each body is followed down its flanks to the foot
   of the slope; a trough that does not reach ground level does not split a body.
3. **Ice base.** The deepest interface where the return brightens again and below which
   there is no layering. It is tracked in free-space-equivalent rows (depth below the
   surface divided by 1.76, which removes the slower wave speed in ice), with the ground
   beside the body as a reference level. Where no interface is visible the base is
   interpolated and marked as inferred.
4. **Mask.** From 5 rows below the surface to 16 rows below the base, so the basal echo
   itself is inside.

The refractive index 1.76 is an assumed constant.

```powershell
python -m roi_editor.batch_icebody run --out outputs/roi_icebody_batch --workers 6
python -m roi_editor.batch_icebody run --out outputs/roi_icebody_batch --workers 6 --resume
python -m roi_editor.batch_icebody verify --batch-root outputs/roi_icebody_batch
python -m roi_editor.batch_icebody attention --batch-root outputs/roi_icebody_batch
python -m roi_editor.batch_icebody prune --batch-root outputs/roi_icebody_batch --exclusions rejected_by_eye.json
```

- `run` writes, per track, `result.json`, an overview image, a thumbnail and, if an ice
  body was found, a version folder with `annotation.json`, one NPZ per region and
  preview images. A track can have several regions when ground separates the ice.
- `verify` checks every exported mask against its boundaries and writes
  `training_candidates.json` for `roi_training.prepare`. It checks consistency between
  files, not whether the mask is right.
- `attention` lists tracks worth a manual look, most suspicious first. It only uses what
  `run` stored, so the rules can be changed and re-applied without recomputing masks.
- `prune` removes the listed tracks, plus any named in `--exclusions`
  (`{"track": "reason"}`), and records them in `removed_tracks.md`.

A track is kept only if no empty column is inside the mask, the mask is not much narrower
than the earlier one, the surface track has no jumps, at most 20% of the base of the track
(30% of any region) is inferred, and no inferred stretch is longer than 200 columns. This
is deliberately strict: for the current training set 1,285 of 3,166 tracks were dropped
and 1,881 (2,204 regions) kept.

After a training manifest has been prepared from a batch, do not prune or edit that batch
again; the manifest pins its content. Put a changed selection into a new directory.

Known problems of the current algorithm (tracks showing them were pruned):

1. Columns without data can end up inside the mask.
2. A smooth rise without layering is sometimes taken for ice, or merged into the flank of
   an ice body.
3. Where the base is invisible but clear layers lie above it, the lower boundary can stop
   too shallow.
4. A few flat areas or slopes with a diffuse subsurface return are selected.
5. Very narrow ice at the end of a track is missed (minimum width 128 columns).

Comparison pictures of the earlier and the new mask:

```powershell
python -m roi_editor.icebody_preview --out outputs/icebody_preview --tracks S_00195201 S_00337302
```

## Connected-layer mask (earlier version)

`detection_core.py` finds columns with several stacked reflectors, `connected.py` joins
the detections of a track into one region on the assumption that the ice is continuous in
between, and `detector.py` turns the result into editable curves (vertical error of the
simplification at most 2 samples). Bridged intervals are stored in `bridge_mask`, so
training can weight them differently.

```powershell
python -m roi_editor.batch --resume --workers 2
python -m roi_editor.verify_batch
```

## Browsing and editing

```powershell
python -m roi_editor.app --batch-root outputs/roi_icebody_batch --output-root outputs/roi_icebody_annotations
```

Open http://127.0.0.1:8765/gallery to page through all tracks (old mask above, new mask
below; green marks a visible base, magenta an inferred one) and http://127.0.0.1:8765 for
the editor. On Windows `start_gallery.cmd` and `start_editor.cmd` do the same. The server
listens on localhost only.

In the editor:

1. Pick a track. The latest manual version is opened if there is one, otherwise the
   automatic result.
2. Set the left and right limit of a region and drag the control points of its upper and
   lower boundary. Double-click near a curve to add a point, right-click to delete one.
   Regions can be added and removed.
3. Zoom in and check the boundaries. Rows are original sample rows, not metres.
4. Tick the confirmation box and save. Every save creates a new version; nothing is
   overwritten.

The display is log-scaled and down-sampled horizontally for wide tracks. The export is
not: it slices the original float array, with no scaling, gain or clipping.

## Export format

`<output root>/<track>/<version>/`, one set of files per region, with 32 pixels of context
around the region:

| File | Contents |
|---|---|
| `annotation.json` | Editable control points, original shape, source path, split, detector parameters |
| `region_001.npz` | Cropped observation, masks, weights and coordinates |
| `region_001_mask.png` | Binary ROI mask of the crop |
| `region_001_preview.png` | Reduced preview for checking |

Main arrays in the NPZ:

| Key | Meaning |
|---|---|
| `input_raw` | Observation crop including context, values and dtype unchanged |
| `annotation_mask` | Region enclosed by the boundaries |
| `valid_mask` | Finite samples |
| `roi_mask` | `annotation_mask & valid_mask` |
| `bridge_mask` | ROI pixels inside a bridged gap (connected mask only) |
| `loss_weight` | 1 inside the ROI, 0.1 for valid context, 0 where invalid |
| `bbox_xyxy_exclusive`, `crop_origin_xy` | Position of the crop in the radargram |
| `top_row_original`, `bottom_row_original` | Boundary rows per ROI column (bottom exclusive) |
| `top_control_points_original`, `bottom_control_points_original` | Control points in original coordinates |

Boundaries are linear between control points and a pixel is inside when
`top(x) <= row < bottom(x)`, so integer boundaries use `ceil`. Regions with crossing
boundaries, no thickness or no valid pixel are rejected.

## Tests

```powershell
python -m unittest roi_editor.test_export roi_editor.test_api roi_editor.test_connected roi_editor.test_batch_api roi_editor.test_batch_export roi_editor.test_icebody roi_editor.test_batch_icebody
python -m roi_editor.app --fixture --port 8766
```

The second command starts the app on a synthetic track for trying out the interface.
