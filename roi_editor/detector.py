"""Turn the detector output into editable boundary curves in original pixel coordinates.

The image is not cropped, resampled or normalized here; only the curves are simplified.
Boundaries are linear between control points, region columns are [x0, x1) and a row
is inside when ceil(top[x]) <= row < ceil(bottom[x]).
"""

from copy import deepcopy

import numpy as np

from .detection_core import PARAMS, SOURCE_PROTOTYPE_SHA256, propose


ADAPTER_VERSION = 1
BOUNDARY_TOLERANCE_SAMPLES = 2.0


def simplify_boundary(x, y, tolerance=BOUNDARY_TOLERANCE_SAMPLES):
    """Simplify a boundary, keeping the endpoints and bounding the vertical error in samples.

    Vertical instead of perpendicular distance (RDP), because the row error is what
    matters when the ROI is rasterized. The number of points is not capped.
    """
    x = np.asarray(x, dtype=np.int64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) < 2:
        raise ValueError("A boundary needs at least two matching x/y points")
    if not np.isfinite(y).all() or np.any(np.diff(x) <= 0):
        raise ValueError("Boundary coordinates must be finite with increasing x")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Boundary tolerance must be finite and nonnegative")

    keep = {0, len(x) - 1}
    pending = [(0, len(x) - 1)]
    while pending:
        a, b = pending.pop()
        if b - a <= 1:
            continue
        estimate = y[a] + (y[b] - y[a]) * (x[a + 1:b] - x[a]) / (x[b] - x[a])
        error = np.abs(y[a + 1:b] - estimate)
        k = int(np.argmax(error))
        if error[k] > tolerance + 1e-9:
            middle = a + 1 + k
            keep.add(middle)
            pending.extend(((a, middle), (middle, b)))
    return [[int(x[i]), float(y[i])] for i in sorted(keep)]


def propose_regions(raw):
    """JSON-serializable proposal for one track.

    Separate detector intervals stay separate regions, even where their padded extents
    overlap. The bottom is the detector's full-width envelope. The surface polyline is
    a rough reference for display only.
    """
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[0] < 128 or raw.shape[1] < 8:
        raise ValueError("The candidate detector needs a 2D radargram of at least 128 rows and 8 columns")
    h, w = raw.shape
    result = propose(raw)
    full_surface = np.asarray(result["surface_row_original"], dtype=np.int64)
    full_bottom = np.asarray(result["bottom_row_original"], dtype=np.int64)
    regions = []
    flags = list(result["report"]["review_reasons"])
    for candidate in result["report"]["regions"]:
        x0, x1 = map(int, candidate["x_range_exclusive"])
        x0, x1 = max(0, x0), min(w, x1)
        if x1 - x0 < 2:
            continue
        x = np.arange(x0, x1)
        top = np.clip(full_surface[x] + 5, 0, h - 1)
        bottom = np.clip(full_bottom[x], 1, h)
        if np.any(bottom <= top):
            # no valid boundary here: flag it and skip
            if "invalid_candidate_boundary_skipped" not in flags:
                flags.append("invalid_candidate_boundary_skipped")
            continue
        # keep the simplified top and bottom at least one sample apart
        tolerance = min(BOUNDARY_TOLERANCE_SAMPLES,
                        max(0.0, (float(np.min(bottom - top)) - 1.0) / 4.0))
        top_points = simplify_boundary(x, top, tolerance)
        bottom_points = simplify_boundary(x, bottom, tolerance)
        tt = np.asarray(top_points)
        bb = np.asarray(bottom_points)
        interp_top = np.interp(x, tt[:, 0], tt[:, 1])
        interp_bottom = np.interp(x, bb[:, 0], bb[:, 1])
        if np.any(interp_top >= interp_bottom):
            raise ValueError("Boundary simplification produced a crossing")
        regions.append({"id": f"region-{len(regions) + 1}",
                        "x0": x0, "x1": x1,
                        "top": top_points, "bottom": bottom_points})

    surface_x = np.unique(np.round(np.linspace(0, w - 1, min(w, 512))).astype(int))
    surface = [[int(x), int(full_surface[x])] for x in surface_x]
    view_y0 = max(0, int(np.percentile(full_surface, 1)) - 100)
    view_y1 = int(np.percentile(full_surface, 99)) + 700
    if regions:
        view_y1 = max(int(np.percentile(full_surface, 99)) + 400,
                      int(max(max(p[1] for p in r["bottom"]) for r in regions)) + 120)
    view_y1 = min(h, max(view_y0 + 100, view_y1))
    return {
        "regions": regions,
        "surface": surface,
        "view_bbox": [0, view_y0, int(w), view_y1],
        "review_reasons": flags,
        "detector": {
            "name": "layered_reflection_heuristic_v3",
            "adapter_version": ADAPTER_VERSION,
            "parameters": deepcopy(PARAMS),
            "provenance": "outputs/auto_roi_pilot_20261111/auto_roi.py",
            "prototype_sha256": SOURCE_PROTOTYPE_SHA256,
            "boundary_simplification_max_error_samples": BOUNDARY_TOLERANCE_SAMPLES,
            "surface_preview_point_limit": 512,
            "surface_reference_is_reviewed": False,
            "report": deepcopy(result["report"]),
        },
    }
