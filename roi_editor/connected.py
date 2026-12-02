"""Connect the detected layer packets of a track into one ROI, assuming the ice is continuous in between.

Only the annotation geometry changes, the radar samples are not touched. Bridged
intervals are marked and the result can be edited in the ROI editor.
"""
from copy import deepcopy

import numpy as np
from scipy.ndimage import gaussian_filter1d, grey_closing

from .detection_core import PARAMS, SOURCE_PROTOTYPE_SHA256, propose
from .detector import BOUNDARY_TOLERANCE_SAMPLES, simplify_boundary


CONNECTION_PARAMS = {
    "notch_close_columns": 161,
    "smooth_sigma_columns": 8.0,
    "surface_margin_samples": 5,
    "long_gap_columns": 400,
    "long_gap_span_fraction": 0.25,
    "preserve_observed_deep_extent": True,
}


def _runs(mask, offset=0):
    """Half-open runs of True values, in original column coordinates."""
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(np.int8))
    return [[int(a + offset), int(b + offset)]
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def connect_profiles(surface, bottom, intervals, height, *, notch_close_columns=161,
                     smooth_sigma_columns=8.0, surface_margin_samples=5):
    """Dense connected geometry and diagnostics, or None if there is nothing to connect.

    The depth (bottom - surface) is interpolated across gaps and the local surface is
    added back. Short shallow notches are closed with a flat morphological closing;
    smoothing never makes the result shallower than a detected bottom. The first and
    last half closing window stay unsmoothed, so the deep boundary does not spread
    outward at the ends.
    """
    surface = np.asarray(surface, dtype=np.float64)
    bottom = np.asarray(bottom, dtype=np.float64)
    if surface.ndim != 1 or bottom.shape != surface.shape or not len(surface):
        raise ValueError("Surface and bottom must be equal-length column profiles")
    if not np.isfinite(surface).all() or not np.isfinite(bottom).all():
        raise ValueError("Candidate coordinate profiles must be finite")
    if height < 2 or not isinstance(notch_close_columns, int) or notch_close_columns < 1 or notch_close_columns % 2 != 1:
        raise ValueError("Closing window must be a positive odd integer")
    if not np.isfinite(smooth_sigma_columns) or smooth_sigma_columns < 0:
        raise ValueError("Smoothing sigma must be finite and nonnegative")
    if surface_margin_samples < 0:
        raise ValueError("Surface margin must be nonnegative")
    support = np.zeros(len(surface), dtype=bool)
    for a, b in intervals:
        a, b = int(a), int(b)
        if a < 0 or b > len(surface) or b <= a:
            raise ValueError("Candidate interval is outside the original image")
        support[a:b] = True
    # columns without usable support get bridged, they are not anchors
    support &= (bottom > surface + surface_margin_samples) & (bottom > 0)
    anchors = np.flatnonzero(support)
    if len(anchors) < 2:
        return None
    x0, x1 = int(anchors[0]), int(anchors[-1] + 1)
    x = np.arange(x0, x1)
    local_support = support[x]
    depth = np.interp(x, anchors, bottom[anchors] - surface[anchors])
    filled = grey_closing(depth, size=notch_close_columns, mode="nearest") if notch_close_columns > 1 else depth.copy()
    smoothed = gaussian_filter1d(filled, smooth_sigma_columns, mode="nearest") if smooth_sigma_columns > 0 else filled
    joined_depth = np.maximum(depth, smoothed)
    edge = min(notch_close_columns // 2, len(x) // 2)
    if edge:
        joined_depth[:edge] = depth[:edge]
        joined_depth[-edge:] = depth[-edge:]
    top = np.clip(surface[x] + surface_margin_samples, 0, height - 1)
    joined_bottom = np.clip(np.maximum(surface[x] + joined_depth, top + 1), 1, height)
    # everything is in sample rows, not metres
    top = np.ceil(top).astype(np.int32)
    joined_bottom = np.ceil(joined_bottom).astype(np.int32)
    if np.any(joined_bottom <= top):
        raise ValueError("Connection produced an empty or crossing column")
    gap_runs = _runs(~local_support, x0)
    gap_lengths = [b-a for a, b in gap_runs]
    gain = joined_bottom - (surface[x] + depth)
    return dict(x=x, top=top, bottom=joined_bottom, support=local_support,
                gap_intervals=gap_runs,
                observed_support_intervals=_runs(local_support, x0),
                diagnostics=dict(
                    x_range_exclusive=[x0, x1],
                    bridged_columns=int((~local_support).sum()),
                    bridged_fraction=float((~local_support).mean()),
                    largest_gap_columns=max(gap_lengths, default=0),
                    largest_gap_span_fraction=float(max(gap_lengths, default=0) / len(x)),
                    notch_filled_columns=int(np.count_nonzero((gain > 1) & local_support)),
                    max_added_depth_samples=float(np.maximum(gain, 0).max(initial=0)),
                    median_added_depth_samples=float(np.median(np.maximum(gain, 0))),
                    source_pixels_modified=False,
                ))


def _editable_region(x, top, bottom, ident):
    # the error bound leaves at least one row per column
    tolerance = min(BOUNDARY_TOLERANCE_SAMPLES,
                    max(0., (float(np.min(bottom - top)) - 1.) / 4.))
    return dict(id=ident, x0=int(x[0]), x1=int(x[-1]+1),
                top=simplify_boundary(x, top, tolerance),
                bottom=simplify_boundary(x, bottom, tolerance))


def propose_connected(raw):
    """Run the detector, connect the packets and return the proposal for the editor."""
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[0] < 128 or raw.shape[1] < 8:
        raise ValueError("The candidate detector needs a 2D radargram of at least 128 rows and 8 columns")
    h, w = raw.shape
    result = propose(raw)
    surface = np.asarray(result['surface_row_original'], dtype=np.int32)
    bottom = np.asarray(result['bottom_row_original'], dtype=np.int32)
    candidates = result['report']['regions']
    intervals = [c['x_range_exclusive'] for c in candidates]
    joined = connect_profiles(surface, bottom, intervals, h,
        notch_close_columns=CONNECTION_PARAMS['notch_close_columns'],
        smooth_sigma_columns=CONNECTION_PARAMS['smooth_sigma_columns'],
        surface_margin_samples=CONNECTION_PARAMS['surface_margin_samples'])
    flags = list(result['report']['review_reasons'])
    original_regions = []
    for candidate in candidates:
        x0, x1 = map(int, candidate['x_range_exclusive'])
        if x1-x0 < 2:
            continue
        xx = np.arange(x0, x1)
        tt = np.clip(surface[xx] + CONNECTION_PARAMS['surface_margin_samples'], 0, h-1)
        bb = np.clip(bottom[xx], 1, h)
        if np.any(bb <= tt):
            flags.append('invalid_original_boundary_columns')
            continue
        original_regions.append(_editable_region(xx, tt, bb, f"candidate-{len(original_regions)+1}"))
    regions = []
    connection = dict(parameters=deepcopy(CONNECTION_PARAMS),
        assumption="all detected layer packets in this radargram belong to a continuous icecap reflection area",
        bridge_method="linear interpolation of bottom-minus-surface, followed by local surface restoration",
        boundary_simplification_max_error_samples=BOUNDARY_TOLERANCE_SAMPLES,
        original_candidate_count=len(candidates), candidate_count=len(candidates), original_regions=original_regions,
        connected_gap_columns=0, bridged_columns=0, bridged_fraction=0.,
        largest_gap_columns=0, largest_gap_span_fraction=0., notch_filled_columns=0,
        max_added_depth_samples=0., median_added_depth_samples=0.,
        gap_intervals=[], observed_support_intervals=[],
        source_pixels_modified=False, horizontal_extrapolation=False)
    if joined is not None:
        regions = [_editable_region(joined['x'], joined['top'], joined['bottom'], 'connected-1')]
        connection.update(joined['diagnostics'])
        connection['connected_gap_columns'] = connection['bridged_columns']
        connection['gap_intervals'] = joined['gap_intervals']
        connection['observed_support_intervals'] = joined['observed_support_intervals']
        if connection['bridged_columns']:
            flags.append('candidate_gaps_connected_by_continuity_prior')
        if (connection['largest_gap_columns'] > CONNECTION_PARAMS['long_gap_columns'] or
                connection['largest_gap_span_fraction'] > CONNECTION_PARAMS['long_gap_span_fraction']):
            flags.extend(['long_gap_bridged', 'long_gap_connected_requires_spot_check'])
        if connection['notch_filled_columns']:
            flags.append('short_shallow_boundary_notches_filled')
        if np.any(joined['bottom'] >= h - 30):
            flags.append('candidate_reaches_recording_bottom')
    else:
        flags.append('no_layer_packet_detected')
    surface_x = np.unique(np.round(np.linspace(0, w-1, min(w, 512))).astype(int))
    surface_preview = [[int(x), int(surface[x])] for x in surface_x]
    y0 = max(0, int(np.percentile(surface, 1))-100)
    y1 = int(np.percentile(surface, 99)) + 700
    if regions:
        y1 = max(int(np.percentile(surface, 99))+400, int(joined['bottom'].max())+120)
    y1 = min(h, max(y0+100, y1))
    flags = list(dict.fromkeys(flags))
    report = deepcopy(result['report'])
    report.update(status='automatic_unreviewed' if regions else 'no_candidate',
                  annotation_status='automatic_unreviewed', reviewed=False,
                  connection=connection, review_reasons=flags,
                  connected_region_count=len(regions))
    return dict(regions=regions, surface=surface_preview, view_bbox=[0, y0, int(w), y1],
        review_reasons=flags,
        detector=dict(name='layered_reflection_connected_v1', adapter_version=1,
            parameters=deepcopy(PARAMS), connection=connection,
            provenance='outputs/auto_roi_pilot_20261111/auto_roi.py',
            prototype_sha256=SOURCE_PROTOTYPE_SHA256,
            boundary_simplification_max_error_samples=BOUNDARY_TOLERANCE_SAMPLES,
            surface_reference_is_reviewed=False, report=report))
