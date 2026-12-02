"""Heuristic detector for layered-reflection candidates (numerical core, no I/O).

The proposals are a starting point for the ROI editor and still need a manual check.
"""

SOURCE_PROTOTYPE_SHA256 = "dc45c4d22a1469d13ced07bd88f63c178fd52b7f78a8b13bc3e47c44caa01a46"

import numpy as np
from scipy.ndimage import (
    gaussian_filter,
    median_filter,
    binary_closing,
    label,
    uniform_filter1d,
    find_objects,
)
from scipy.signal import find_peaks

PARAMS = dict(
    row_block=2,
    col_block=8,
    surface_search_start_fraction=0.5,
    surface_exclusion_samples=40,
    min_layer_peaks=3,
    min_span_samples=70,
    ridge_noise_quantile=0.995,
    min_ridge_log10=0.025,
    min_interval_columns=128,
    gap_close_columns=80,
    edge_margin_columns=32,
    deep_margin_samples=30,
    min_power_excess_log10=0.10,
    min_connected_ridge_columns=96,
    max_depth_search_samples=1500,
)


def components(mask):
    ids, n = label(mask)
    return [np.flatnonzero(ids == i) for i in range(1, n + 1)]


def propose(raw):
    raw = np.asarray(raw, np.float32)
    h, w = raw.shape
    dy, dx = PARAMS['row_block'], PARAMS['col_block']
    valid = np.isfinite(raw) & (raw > 0)
    if valid.sum() < 0.1 * raw.size:
        raise ValueError('Too few finite positive power samples for logarithmic detection')
    hp = int(np.ceil(h / dy)) * dy
    wp = int(np.ceil(w / dx)) * dx
    pad = np.zeros((hp, wp), np.float32)
    counts = np.zeros((hp, wp), np.float32)
    pad[:h, :w] = np.where(valid, raw, 0)
    counts[:h, :w] = valid
    sm = pad.reshape(hp // dy, dy, wp // dx, dx).sum(axis=(1, 3))
    ct = counts.reshape(hp // dy, dy, wp // dx, dx).sum(axis=(1, 3))
    mean = sm / np.maximum(ct, 1)
    available = ct >= dy * dx * 0.5
    floor = max(float(np.median(mean[available])) * 1e-4, 1e-12)
    logp = np.log10(np.maximum(mean, floor)).astype(np.float32)
    # background level from the rows before the surface echo
    bgrows = slice(int(0.10 * len(logp)), int(0.35 * len(logp)))
    bgavailable = available[bgrows]
    if not bgavailable.any():
        raise ValueError('No usable samples in the pilot background-reference band')
    background = np.where(bgavailable, logp[bgrows], np.nan)
    bgmed = np.full(logp.shape[1], float(np.nanmedian(background)), np.float32)
    has_background = bgavailable.any(axis=0)
    bgmed[has_background] = np.nanmedian(background[:, has_background], axis=0)
    logp = np.where(available, logp, bgmed[None, :])
    smooth = gaussian_filter(logp, sigma=(1.0, 1.0))
    r0 = int(len(logp) * PARAMS['surface_search_start_fraction'])
    r1 = len(logp) - 20
    candidates = []
    unaries = []
    colvalid = available[r0:r1].mean(axis=0) > 0.5
    for j in range(smooth.shape[1]):
        prof = smooth[r0:r1, j]
        peaks, _ = find_peaks(prof, distance=8, prominence=0.08)
        peaks = np.unique(np.r_[peaks, np.argmax(prof)])
        peaks = peaks[np.argsort(prof[peaks])[-8:]] + r0
        candidates.append(peaks)
        unaries.append(-smooth[peaks, j])
    costs = unaries[0]
    back = []
    for j in range(1, len(candidates)):
        delta = np.abs(candidates[j][:, None] - candidates[j - 1][None, :])
        transition = costs[None, :] + np.minimum(0.04 * delta, 2.5)
        idx = np.argmin(transition, axis=1)
        back.append(idx)
        costs = unaries[j] + transition[np.arange(len(idx)), idx]
        costs -= costs.min()
    k = int(np.argmin(costs))
    surface = np.zeros(len(candidates), np.int32)
    surface[-1] = candidates[-1][k]
    for j in range(len(candidates) - 1, 0, -1):
        k = int(back[j - 1][k])
        surface[j - 1] = candidates[j - 1][k]
    surface = median_filter(surface, size=3, mode='nearest')
    surface_strength = smooth[surface, np.arange(len(surface))] - bgmed
    colvalid &= surface_strength > 0.2

    # several vertical ridges mean several reflectors, not one broad bright smear
    ridge = gaussian_filter(logp, sigma=(1.0, 1.2)) - gaussian_filter(logp, sigma=(6.0, 1.2))
    bg = ridge[bgrows]
    bg_finite = bg[bgavailable]
    cutoff = max(float(np.quantile(bg_finite, PARAMS['ridge_noise_quantile'])), PARAMS['min_ridge_log10'])
    bgmad = max(float(np.median(np.abs(bg_finite - np.median(bg_finite)))) * 1.4826, 0.004)
    gy, gx = np.gradient(gaussian_filter(logp, sigma=(1.0, 1.0)))
    jyy = gaussian_filter(gy * gy, (2.0, 2.0))
    jxx = gaussian_filter(gx * gx, (2.0, 2.0))
    jyx = gaussian_filter(gy * gx, (2.0, 2.0))
    coherence = np.sqrt((jyy - jxx) ** 2 + 4 * jyx**2) / (jyy + jxx + 1e-9)
    vertical_fraction = jyy / (jyy + jxx + 1e-9)
    # allow dipping layers, reject near-vertical stripes
    power_cutoff = np.maximum(
        np.quantile(smooth[bgrows], PARAMS['ridge_noise_quantile'], axis=0) - bgmed,
        PARAMS['min_power_excess_log10'],
    )
    evidence = (ridge > cutoff) & (coherence > 0.25) & (vertical_fraction > 0.04) & available
    evidence &= (smooth - bgmed[None, :]) > power_cutoff[None, :]
    evidence &= uniform_filter1d(evidence.astype(np.float32), size=5, axis=1, mode='nearest') >= 0.4
    # a deep boundary needs support from neighbouring columns; closing only connects
    connected = binary_closing(evidence, structure=np.ones((3, 5), bool))
    ids, _ = label(connected, structure=np.ones((3, 3), bool))
    accepted_ids = []
    for ident, box in enumerate(find_objects(ids), 1):
        if box is not None and (box[1].stop - box[1].start) * dx >= PARAMS['min_connected_ridge_columns']:
            accepted_ids.append(ident)
    evidence &= np.isin(ids, accepted_ids)
    start = PARAMS['surface_exclusion_samples'] // dy
    peak_depths = []
    npeaks = []
    deepest = []
    span = []
    maxdepth = min(PARAMS['max_depth_search_samples'] // dy, len(logp) - 1)
    heat = np.zeros((maxdepth, len(surface)), np.float32)
    for j, s in enumerate(surface):
        end = min(len(logp), s + maxdepth)
        heat[: end - s, j] = np.maximum(ridge[s:end, j], 0)
        pk, _ = find_peaks(ridge[s + start : end, j], height=cutoff, prominence=2 * bgmad, distance=6)
        pk = pk + s + start
        pk = pk[evidence[pk, j]] if len(pk) else pk
        ds = pk - s
        peak_depths.append(ds)
        npeaks.append(len(ds))
        deepest.append(int(ds.max()) if len(ds) else 0)
        span.append(int(ds.max() - ds.min()) if len(ds) > 1 else 0)
    npeaks = np.asarray(npeaks)
    deepest = np.asarray(deepest)
    span = np.asarray(span)
    count_smooth = median_filter(npeaks, size=7, mode='nearest')
    eligible = (
        (count_smooth >= PARAMS['min_layer_peaks'])
        & (median_filter(span, size=7) * dy >= PARAMS['min_span_samples'])
        & colvalid
    )
    closed = binary_closing(
        eligible, structure=np.ones(PARAMS['gap_close_columns'] // dx + 1), border_value=0
    )
    groups = [g for g in components(closed) if len(g) * dx >= PARAMS['min_interval_columns']]
    xc = np.minimum(np.arange(len(surface)) * dx + (dx - 1) / 2, w - 1)
    fullsurface = np.round(np.interp(np.arange(w), xc, surface * dy + (dy - 1) / 2)).astype(np.int32)
    fullvalid = np.isfinite(raw)
    mask = np.zeros(raw.shape, bool)
    bottom_full = np.full(w, -1, np.int32)
    regions = []
    for g in groups:
        lo = max(0, int(g[0] * dx) - PARAMS['edge_margin_columns'])
        hi = min(w, int((g[-1] + 1) * dx) + PARAMS['edge_margin_columns'])
        known = g[(npeaks[g] >= 2) & colvalid[g]]
        if len(known) < 3:
            continue
        bottoms = (surface[known] + deepest[known]) * dy + PARAMS['deep_margin_samples']
        # median filter removes isolated deep picks
        bottoms = median_filter(bottoms, size=min(9, len(bottoms) // 2 * 2 + 1), mode='nearest')
        xx = np.arange(lo, hi)
        bb = np.round(np.interp(xx, xc[known], bottoms)).astype(np.int32)
        bb = np.clip(np.maximum(bb, fullsurface[xx] + 40), 0, h)
        top = fullsurface[xx] + 5
        yy = np.arange(h)[:, None]
        part = (yy >= top) & (yy < bb) & fullvalid[:, lo:hi]
        mask[:, lo:hi] |= part
        bottom_full[lo:hi] = np.maximum(bottom_full[lo:hi], bb)
        regions.append(
            dict(
                x_range_exclusive=[lo, hi],
                bbox_xyxy_exclusive=[lo, int(top.min()), hi, int(bb.max())],
                supported_columns_fraction=float(eligible[g].mean()),
                median_peak_count=float(np.median(npeaks[g])),
                median_depth_extent_samples=float(np.median(bb - top)),
            )
        )
    flags = ['not_geologic_classification', 'bottom_boundary_requires_review', 'noise_reference_unverified']
    if not has_background.all() or bgavailable.mean() < 0.95:
        flags.append('background_reference_has_missing_data')
    jumps = int(np.sum(np.abs(np.diff(fullsurface)) > 50))
    if jumps:
        flags.append('surface_discontinuities')
    if not regions:
        flags.append('no_layer_packet_detected')
    if mask.any() and np.any(bottom_full >= h - 30):
        flags.append('candidate_reaches_recording_bottom')
    return dict(
        surface_row_original=fullsurface,
        roi_mask=mask,
        valid_mask=fullvalid,
        bottom_row_original=bottom_full,
        feature_x_original=xc,
        layer_peak_count=npeaks,
        layer_peak_count_smoothed=count_smooth,
        ridge_evidence_aligned=heat,
        eligible_columns=eligible,
        report=dict(
            status='review_required' if regions else 'no_candidate',
            regions=regions,
            review_reasons=flags,
            surface_jumps_over_50_samples=jumps,
            ridge_cutoff_log10=cutoff,
            noise_ridge_mad=bgmad,
            accepted_ridge_components=len(accepted_ids),
            roi_fraction=float(mask.mean()),
            no_ice_land_or_bed_classification=True,
            source_pixels_modified=False,
            training_data_updated=False,
        ),
    )
