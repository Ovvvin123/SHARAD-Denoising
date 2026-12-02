"""Ice-body mask proposal: from the surface down to the ice base, over ice columns only.

The mask should hold the return of the layered ice and nothing else: not the ground on
either side, not the diffuse basal return underneath, nothing above the surface echo.

Steps, in the order they are applied:
  1. Surface      The surface row of every column comes from the existing tracker
                  (roi_editor.detection_core) and is interpolated across columns without data.
  2. Ice columns  Ground has a single echo with nothing structured beneath it. A column
                  belongs to an ice body when the samples below its surface are clearly
                  above the noise level and contain at least one further interface. Each
                  body is then followed down its flanks to the foot of the slope, because
                  a steep flank returns little from below its surface.
  3. Ice base     Within a body the base is the deepest interface where the return
                  brightens again (dark ice above, brighter base below). It is tracked along
                  the track in free-space-equivalent rows, where the slower wave speed in
                  ice is removed and the base is much smoother than in the raw image.
                  The ground beside the body gives a reference level: the base may not lie
                  far below it, and where no interface is visible the tracked curve stays
                  close to it instead of jumping up to a layer inside the ice. Columns
                  without a visible interface are marked `inferred`.
  4. Mask         rows  surface + surface_margin  <=  row  <  base + base_margin.
                  The basal echo itself stays inside, what lies below it is left out.
                  Stretches where the tracked base coincides with the surface are ground
                  and split the body into separate regions.

All of this is heuristic and the masks need spot checks by eye. The wave speed in ice
(PARAMS['ice_index']) is an assumed constant.
"""
import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, gaussian_filter, median_filter

from .detection_core import propose

PARAMS = dict(
    zero_fill_below=1e-7,         # samples at or below this are padding, not observations
    data_gap_guard_columns=24,    # the surface is interpolated this far beyond columns without data
    col_block=8,                  # columns averaged before any decision
    ice_index=1.76,               # sqrt(3.1): rows of delay in ice per row of delay in free space
    floor_rows=(0.10, 0.35),      # image-height fractions above the surface used for the noise level
    floor_smooth_columns=65,
    max_depth_samples=1400,       # raw rows examined below the surface
    surface_margin_samples=5,     # the mask starts this far below the surface echo
    base_margin_samples=16,       # keeps the basal echo inside the mask
    smooth_sigma=(1.5, 2.0),      # (free-space rows, column blocks) applied to log power
    edge_below_rows=10,           # brightness just below a candidate interface ...
    edge_above_rows=(24, 2),      # ... minus brightness in this span above it
    min_ice_rows=15,              # free-space rows; shallower interfaces belong to the surface echo
    dark_above=0.35,              # natural log; a span brighter than this above an interface is not dark ice
    clear_edge=0.20,              # natural-log brightening beyond this counts as an interface
    structure_threshold=1.0,      # summed interface strength below the surface that makes a column an ice column
    excess_window_rows=(15, 150),
    excess_threshold=0.30,        # mean power above the noise level, as a fraction of it
    gap_close_blocks=10,
    min_region_columns=128,
    flank_look_blocks=30,         # a flank is followed while lower ground lies within this distance ...
    flank_min_drop_rows=12,       # ... at least this many rows further down ...
    flank_min_slope_rows=1.5,     # ... and at least this steep, in rows per block
    flank_max_blocks=150,
    own_echo_rows=12,             # rows directly below an interface that belong to its own echo
    deeper_edge_weight=0.3,       # credit lost per unit of layer-like structure beneath an interface
    land_within_rows=30,          # a surface this close to the ground level may be bare ground
    track_step_cost=0.12,         # per free-space row of change between neighbouring blocks
    below_ground_tolerance_rows=25,
    ground_pull=0.001,            # cost per free-space row between the base and the ground level
    no_ice_evidence=0.25,         # an interface must beat this for a column beside ground to count as ice
    bare_height_cost=0.02,        # cost of calling a column bare, per free-space row its surface stands above the ground
    inferred_below=0.12,          # tracked evidence below this marks the column as inferred
    edge_hold_blocks=4,           # within this many blocks of a body's edge ...
    edge_hold_rows=40,            # ... the base may not differ this much from its level just inside
    min_thickness_samples=25,     # raw rows; thinner stretches are ground
    min_median_thickness_samples=60,
    narrow_region_columns=512,    # regions narrower than this must be convincing on their own:
    narrow_min_thickness_samples=100,
    narrow_max_inferred=0.8,
)


def _window_mean(values, start, stop):
    """Mean over rows [r + start, r + stop) for every row r, clamped at the array edges."""
    cumulative = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0, dtype=np.float64)])
    rows = np.arange(values.shape[0])
    low, high = np.clip(rows + start, 0, len(rows)), np.clip(rows + stop, 0, len(rows))
    return (cumulative[high] - cumulative[low]) / np.maximum(high - low, 1)[:, None]


def _runs(mask):
    edges = np.diff(np.r_[False, np.asarray(mask, bool), False].astype(np.int8))
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def column_floor(raw, valid):
    """Noise level of every column from samples well above the surface, smoothed along the track."""
    height = raw.shape[0]
    band = slice(int(PARAMS['floor_rows'][0] * height), int(PARAMS['floor_rows'][1] * height))
    count = valid[band].sum(axis=0)
    mean = np.where(valid[band], raw[band], 0).sum(axis=0, dtype=np.float64) / np.maximum(count, 1)
    good = count >= 0.5 * (band.stop - band.start)
    if good.sum() < 2:
        raise ValueError('Too few valid samples above the surface for a noise level')
    columns = np.arange(raw.shape[1])
    mean = np.interp(columns, columns[good], mean[good])
    size = PARAMS['floor_smooth_columns']
    return np.convolve(np.pad(mean, size // 2, mode='edge'), np.ones(size) / size, mode='valid')


def aligned_blocks(raw, valid, floor, surface):
    """Power relative to the noise level, by depth below each column's own surface, averaged over column blocks."""
    height, width = raw.shape
    block, depth = PARAMS['col_block'], PARAMS['max_depth_samples']
    count = int(np.ceil(width / block))
    offsets = np.arange(depth)[:, None]
    result = np.full((depth, count), np.nan, np.float32)
    step = 64
    for first in range(0, count, step):
        columns = np.arange(first * block, min((first + step) * block, width))
        rows = surface[columns][None, :] + offsets
        inside = rows < height
        rows = np.minimum(rows, height - 1)
        inside &= valid[rows, columns[None, :]]
        values = np.where(inside, raw[rows, columns[None, :]] / floor[columns][None, :], np.nan)
        pad = (-len(columns)) % block
        if pad:
            values = np.concatenate([values, np.full((depth, pad), np.nan)], axis=1)
        grouped = values.reshape(depth, -1, block)
        seen = np.isfinite(grouped).sum(axis=2)
        total = np.nansum(grouped, axis=2)
        result[:, first:first + grouped.shape[1]] = np.where(seen >= block // 2, total / np.maximum(seen, 1), np.nan)
    return result


def to_free_space(aligned):
    """Resample depth below the surface from raw rows in ice to free-space-equivalent rows."""
    index = PARAMS['ice_index']
    depth, count = aligned.shape
    rows = int(depth / index)
    filled = np.where(np.isfinite(aligned), aligned, 1.).astype(np.float64)      # missing behaves like noise
    cumulative = np.vstack([np.zeros((1, count)), np.cumsum(filled, axis=0)])
    edges = np.arange(rows + 1) * index
    low = np.minimum(np.floor(edges).astype(int), depth)
    high = np.minimum(low + 1, depth)
    fraction = (edges - low)[:, None]
    at_edges = cumulative[low] * (1 - fraction) + cumulative[high] * fraction
    return np.diff(at_edges, axis=0) / index


def extend_to_foot(ice, surface_block):
    """Grow every ice body down its flanks to the foot of the slope, stepping over benches."""
    ice = ice.copy()
    count, look = len(ice), PARAMS['flank_look_blocks']
    for j0, j1 in _runs(ice):
        for start, direction in ((j1 - 1, 1), (j0, -1)):
            j = start
            while abs(j - start) < PARAMS['flank_max_blocks']:
                ahead = np.arange(1, look + 1) * direction + j
                ahead = ahead[(ahead >= 0) & (ahead < count)]
                if not len(ahead):
                    break
                lowest = int(ahead[np.argmax(surface_block[ahead])])
                drop = surface_block[lowest] - surface_block[j]
                # A flank is steep; a gently sloping terrace or plain beside the body is not followed.
                if drop < max(PARAMS['flank_min_drop_rows'], PARAMS['flank_min_slope_rows'] * abs(lowest - j)):
                    break
                ice[min(j, lowest):max(j, lowest) + 1] = True
                j = lowest
    return ice


def merge_across_troughs(ice, surface_block):
    """Join neighbouring ice bodies while the surface between them stays above the ground at their outer feet.

    A trough that does not come down to the ground level has not exposed the ground, so
    both sides are one body. A gap whose floor is at that level separates two bodies.
    """
    ice = ice.copy()
    merged = True
    while merged:
        merged = False
        runs = _runs(ice)
        for (a0, a1), (b0, b1) in zip(runs, runs[1:]):
            floor_between = surface_block[a1:b0].max()                       # lowest point, largest row
            outer_foot = max(surface_block[a0], surface_block[b1 - 1])       # the lower of the two outer feet
            if floor_between < outer_foot - PARAMS['land_within_rows']:
                ice[a1:b0] = True
                merged = True
                break
    return ice


def ground_level(surface_block, ice, usable_block, start, direction, summit):
    """Ground level beside an ice body: (median surface row or None, whether ground was seen at all).

    A stretch of ground needs 8 blocks, or 2 when it is the floor of a trough between two
    ice bodies. A level that is not clearly lower than the body's highest point (`summit`,
    a row) is not a reference level; the second value then still reports that ground was seen.
    """
    rows, k, closed = [], start, False
    while 0 <= k < len(ice) and len(rows) < 16 and abs(k - start) < 400:
        if not ice[k] and usable_block[k]:
            rows.append(surface_block[k])
        elif rows:
            closed = bool(ice[k])
            break
        k += direction
    if len(rows) < (2 if closed else 8):
        return None, False
    level = float(np.median(rows))
    return (level if level - summit >= PARAMS['land_within_rows'] else None), True


def track_base(cost, allowed):
    """Path of least cost through one ice body; a change of row between blocks costs in proportion to its size.

    Rows are free-space rows on a common grid. Every block must have at least one allowed row.
    """
    rows, count = cost.shape
    if not allowed.any(axis=0).all():
        raise ValueError('Every block needs at least one allowed row')
    index = np.arange(rows)
    ramp = PARAMS['track_step_cost'] * index
    unary = np.where(allowed, cost, 1e9)
    total = unary[:, 0].copy()
    back = np.zeros((rows, count), np.int32)
    for j in range(1, count):
        # min over r' of total[r'] + step_cost * |r - r'|, split into predecessors above and below r
        upper = total - ramp
        upper_min = np.minimum.accumulate(upper)
        upper_arg = np.maximum.accumulate(np.where(upper <= upper_min, index, 0))
        lower = (total + ramp)[::-1]
        lower_min = np.minimum.accumulate(lower)
        lower_arg = (rows - 1 - np.maximum.accumulate(np.where(lower <= lower_min, index, 0)))[::-1]
        from_upper, from_lower = upper_min + ramp, lower_min[::-1] - ramp
        use_upper = from_upper <= from_lower
        back[:, j] = np.where(use_upper, upper_arg, lower_arg)
        total = np.where(use_upper, from_upper, from_lower) + unary[:, j]
    path = np.zeros(count, np.int64)
    path[-1] = int(np.argmin(total))
    for j in range(count - 1, 0, -1):
        path[j - 1] = back[path[j], j]
    return path


def propose_icebody(raw):
    """Return ice-body regions with dense top/bottom rows in original coordinates, plus diagnostics."""
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[0] < 512 or raw.shape[1] < 64:
        raise ValueError('The ice-body detector needs a 2D radargram of at least 512 rows and 64 columns')
    height, width = raw.shape
    block, index = PARAMS['col_block'], PARAMS['ice_index']
    valid = np.isfinite(raw) & (raw > PARAMS['zero_fill_below'])
    usable = valid[height // 2:].mean(axis=0) > 0.5
    # The tracked surface is unreliable next to columns without data, so it is interpolated across them.
    guard = PARAMS['data_gap_guard_columns']
    trusted = usable & ~binary_dilation(~usable, structure=np.ones(2 * guard + 1, bool))
    if trusted.sum() < 2:
        raise ValueError('Too few columns with data')
    legacy = propose(np.where(valid, raw, np.nan))
    columns = np.arange(width)
    surface = np.round(np.interp(columns, columns[trusted],
                                 np.asarray(legacy['surface_row_original'])[trusted])).astype(np.int64)
    floor = column_floor(raw, valid)
    below = to_free_space(aligned_blocks(raw, valid, floor, surface))      # (free-space depth, block)
    depth_rows, count = below.shape
    centre = np.minimum(np.arange(count) * block + (block - 1) / 2, width - 1)
    surface_block = np.round(np.interp(centre, columns, surface)).astype(np.int64)
    usable_block = np.array([usable[j * block:(j + 1) * block].mean() >= 0.5 for j in range(count)])
    # Blocks without data take a blend of their neighbours for the decisions below; their samples stay invalid.
    for a, b in _runs(~usable_block):
        if a > 0 and b < count:
            weight = (np.arange(a, b) - (a - 1)) / (b - a + 1)
            below[:, a:b] = below[:, [a - 1]] * (1 - weight) + below[:, [b]] * weight
        elif a > 0 or b < count:
            below[:, a:b] = below[:, [a - 1 if a > 0 else b]]

    # Common grid of absolute free-space rows: the surface keeps its row, the ice below it is compressed.
    origin = int(surface_block.min())
    grid_rows = int(surface_block.max() - origin + depth_rows)
    surface_on_grid = surface_block - origin
    frame = np.ones((grid_rows, count))
    place = surface_on_grid[None, :] + np.arange(depth_rows)[:, None]
    block_index = np.arange(count)[None, :]
    frame[place, block_index] = below
    smooth = gaussian_filter(np.log(np.maximum(frame, 0.05)), sigma=PARAMS['smooth_sigma'], mode='nearest')
    above_far, above_near = PARAMS['edge_above_rows']
    above = _window_mean(smooth, -above_far, -above_near)
    edge = _window_mean(smooth, 0, PARAMS['edge_below_rows']) - above        # brightening across a row

    # Ice columns: clear return below the surface that contains interfaces (ground and diffuse
    # terraces have a return that only fades with depth), then down the flanks to the foot.
    first, last = PARAMS['excess_window_rows']
    excess = below[first:last].mean(axis=0) - 1
    structure = np.maximum(edge - PARAMS['clear_edge'], 0)[place, block_index][PARAMS['min_ice_rows']:].sum(axis=0)
    core = (excess > PARAMS['excess_threshold']) & (structure > PARAMS['structure_threshold'])
    core = median_filter(core.astype(np.uint8), size=5, mode='nearest').astype(bool)
    core = binary_closing(core, structure=np.ones(PARAMS['gap_close_blocks'] + 1, bool), border_value=0)
    smooth_surface = median_filter(surface_block, size=9, mode='nearest')
    ice = merge_across_troughs(extend_to_foot(core, smooth_surface), smooth_surface)

    # The base is the deepest interface: an interface loses credit for all layer-like structure below it.
    # Layers inside the ice have the base and usually further layers beneath them; the base has none.
    # "Layer-like" brightening has dark ice directly above it; texture inside an already bright,
    # diffuse zone (the basal return) does not and is therefore not counted against the base.
    clear = np.maximum(edge - np.maximum(above - PARAMS['dark_above'], 0) - PARAMS['clear_edge'], 0)
    beneath = np.cumsum(clear[::-1], axis=0)[::-1]
    skip = PARAMS['own_echo_rows']
    beneath = np.vstack([beneath[skip:], np.zeros((skip, count))])
    evidence = edge - PARAMS['deeper_edge_weight'] * beneath
    grid = np.arange(grid_rows)[:, None]
    depth_on_grid = grid - surface_on_grid[None, :]
    searchable = (depth_on_grid >= PARAMS['min_ice_rows']) & (depth_on_grid < depth_rows - 1)

    results = []
    for j0, j1 in _runs(ice):
        if (j1 - j0) * block < PARAMS['min_region_columns']:
            continue
        span = np.arange(j0, j1)
        summit = float(surface_block[j0:j1].min())
        left, left_seen = ground_level(surface_block, ice, usable_block, j0 - 1, -1, summit)
        right, right_seen = ground_level(surface_block, ice, usable_block, j1, 1, summit)
        if left is None and right is None and (left_seen or right_seen):
            continue                                        # no higher than the ground beside it: not an ice body
        cost = -evidence[:, j0:j1]
        allowed = searchable[:, j0:j1].copy()
        ground = None
        if left is not None or right is not None:
            # Ground on at least one side: the base stays near or above that level, and a column
            # whose surface is about at that level may be bare ground (base = surface).
            ground = np.interp(span, [j0, j1 - 1], [left if left is not None else right,
                                                    right if right is not None else left]) - origin
            allowed &= grid <= (ground + PARAMS['below_ground_tolerance_rows'])[None, :]
            cost = cost + PARAMS['ground_pull'] * np.abs(grid - ground[None, :])
            at_surface = surface_on_grid[span]
            # Bare ground is free where the surface is about at the ground level and increasingly
            # costly the higher the surface stands above it, so flanks and troughs stay part of the body.
            raised = np.maximum(ground - PARAMS['land_within_rows'] - at_surface, 0)
            local = np.arange(j1 - j0)
            allowed[at_surface, local] = True
            cost[at_surface, local] = -PARAMS['no_ice_evidence'] + PARAMS['bare_height_cost'] * raised
        path = track_base(cost, allowed)
        strength = evidence[path, span]
        bare = path == surface_on_grid[span]                    # base at the surface: ground, not ice
        seen = strength >= PARAMS['inferred_below']
        # Where no interface is visible, connect the visible stretches (and the bare ground) by a straight
        # line in free-space rows instead of keeping whatever the tracker settled on.
        anchors = np.flatnonzero(seen | bare)
        level = path.astype(np.float64)
        visible = np.flatnonzero(seen & ~bare)
        if len(visible):
            # Bare ground next to ice whose base lies higher than that ground (ice resting on a raised
            # basal surface): the base keeps its level up to the edge of the ice instead of dipping to the ground.
            nearest = visible[np.abs(visible[None, :] - np.flatnonzero(bare)[:, None]).argmin(axis=1)] if bare.any() else []
            level[bare] = np.minimum(level[bare], level[nearest])
        if len(anchors) >= 2:
            level = np.interp(np.arange(len(path)), anchors, level[anchors])
            level = np.where(bare, level, np.maximum(level, surface_on_grid[span] + PARAMS['min_ice_rows']))
        # A cliff at the edge of a body returns a strong echo from its wall. The base is not allowed to
        # change level abruptly within the last few blocks; it keeps the level it has just inside.
        hold = PARAMS['edge_hold_blocks']
        if len(level) > 3 * hold:
            for part, inner in ((slice(0, hold), level[hold]), (slice(len(level) - hold, None), level[-hold - 1])):
                abrupt = (np.abs(level[part] - inner) > PARAMS['edge_hold_rows']) & ~bare[part]
                level[part] = np.where(abrupt, inner, level[part])
                seen[part] &= ~abrupt
        strength = np.where(seen | bare, strength, -np.inf)

        # Dense boundaries in original rows. The base level is interpolated between blocks and the
        # thickness taken against each column's own surface, so the base mirrors the surface relief
        # as the slower wave speed in ice requires. A base at the surface means no ice.
        x = np.arange(j0 * block, min(j1 * block, width))
        base_free = np.interp(x, centre[j0:j1], level + origin)
        thickness = np.maximum(base_free - surface[x], 0) * index
        top = surface[x] + PARAMS['surface_margin_samples']
        bottom = np.minimum(np.round(surface[x] + thickness).astype(np.int64) + PARAMS['base_margin_samples'], height)
        bottom = median_filter(bottom, size=9, mode='nearest')
        inferred = np.interp(x, centre[j0:j1], (strength < PARAMS['inferred_below']).astype(float)) > 0.5
        for a, b in _runs(thickness >= PARAMS['min_thickness_samples']):
            part = slice(a, b)
            median_thickness = float(np.median(thickness[part]))
            if b - a < PARAMS['min_region_columns'] or median_thickness < PARAMS['min_median_thickness_samples']:
                continue
            if b - a < PARAMS['narrow_region_columns'] and (
                    median_thickness < PARAMS['narrow_min_thickness_samples']
                    or inferred[part].mean() > PARAMS['narrow_max_inferred']):
                continue
            above_ground = None
            if ground is not None:
                ground_here = np.interp(x[part], centre[j0:j1], ground + origin)
                above_ground = float(np.median(ground_here - base_free[part]))
            results.append(dict(
                x0=int(x[a]), x1=int(x[b - 1] + 1), top=top[part].astype(np.int64), bottom=bottom[part].astype(np.int64),
                inferred=inferred[part], usable=usable[x[part]],
                inferred_fraction=float(inferred[part].mean()),
                ground_reference=dict(left=left is not None, right=right is not None),
                base_above_ground_rows=above_ground,
                touches_track_edge=bool(x[a] == 0 or x[b - 1] == width - 1),
                contains_data_gap=bool((~usable[x[part]]).any())))
    return dict(regions=results, surface=surface, floor=floor, usable_columns=usable,
                block=dict(centre=centre, surface=surface_block, excess=excess, structure=structure,
                           core=core, ice=ice),
                parameters=dict(PARAMS), legacy=legacy['report'])
