import unittest

import numpy as np

from roi_editor import icebody
from roi_editor.icebody import PARAMS

FLOOR, GROUND, INDEX = 1e-4, 2600, PARAMS['ice_index']


def radargram(mound=(600, 1000), no_base=None, gap=None, terrace=None, width=1600, seed=0):
    """Speckle with a surface echo; inside `mound` an ice body with two layers and a base at the ground level.

    The base sits (ground - surface) * INDEX rows below the surface, as it would for ice
    resting on the level of the surrounding ground and a slower wave speed in the ice.
    `no_base` is a column range whose basal echo is left out. `terrace` is a column range
    of raised ground whose return only fades with depth, without any interface.
    """
    rng = np.random.default_rng(seed)
    raw = (FLOOR * rng.gamma(4, .25, (3600, width))).astype(np.float32)
    columns = np.arange(width)
    surface = np.full(width, GROUND)
    if mound is not None:
        a, b = mound
        inside = (columns >= a) & (columns < b)
        surface[inside] = GROUND - np.round(300 * np.sin(np.pi * (columns[inside] - a) / (b - a))).astype(int)
    thickness = np.round((GROUND - surface) * INDEX).astype(int)
    if terrace is not None:
        surface[terrace[0]:terrace[1]] = GROUND - 150
    for column in columns:
        s, t = surface[column], thickness[column]
        raw[s:s + 3, column] *= 60
        if terrace is not None and terrace[0] <= column < terrace[1]:
            raw[s + 3:s + 403, column] *= 1 + 3 * np.exp(-np.arange(400) / 80)
            continue
        for depth in (40, 110):
            if t > depth + 40:
                raw[s + depth:s + depth + 4, column] *= 6
        if t > 25 and not (no_base is not None and no_base[0] <= column < no_base[1]):
            raw[s + t:s + t + 6, column] *= 8
    if gap is not None:
        raw[:, gap[0]:gap[1]] = 1e-9
    return raw, surface, thickness


class IceBodyTests(unittest.TestCase):
    def test_body_is_found_from_the_surface_to_its_base(self):
        raw, surface, thickness = radargram()
        result = icebody.propose_icebody(raw)
        self.assertEqual(len(result['regions']), 1)
        region = result['regions'][0]
        self.assertLess(abs(region['x0'] - 600), 60)
        self.assertLess(abs(region['x1'] - 1000), 60)
        x = np.arange(region['x0'], region['x1'])
        thick = thickness[x] > 80
        # The inherited surface tracker works on 2 x 8 blocks and lags a few rows on a steep slope.
        np.testing.assert_allclose(region['top'][thick], surface[x][thick] + PARAMS['surface_margin_samples'], atol=10)
        expected = surface[x] + thickness[x] + PARAMS['base_margin_samples']
        self.assertLess(np.median(np.abs(region['bottom'][thick] - expected[thick])), 12)
        self.assertLess(region['inferred_fraction'], 0.25)
        self.assertEqual(region['ground_reference'], dict(left=True, right=True))
        self.assertFalse(region['touches_track_edge'] or region['contains_data_gap'])
        self.assertTrue(np.all(region['bottom'] > region['top']))

    def test_ground_alone_gives_no_region(self):
        raw, _, _ = radargram(mound=None)
        self.assertEqual(icebody.propose_icebody(raw)['regions'], [])

    def test_columns_without_data_do_not_split_the_body_or_bend_the_surface(self):
        raw, surface, _ = radargram(gap=(790, 805))
        result = icebody.propose_icebody(raw)
        self.assertEqual(len(result['regions']), 1)
        region = result['regions'][0]
        self.assertTrue(region['x0'] < 700 and region['x1'] > 900 and region['contains_data_gap'])
        self.assertFalse(result['usable_columns'][790:805].any())
        self.assertLess(np.abs(result['surface'][760:835] - surface[760:835]).max(), 12)

    def test_stretch_without_a_visible_base_is_bridged_and_marked_inferred(self):
        raw, surface, thickness = radargram(mound=(450, 1150), no_base=(740, 860))
        result = icebody.propose_icebody(raw)
        self.assertEqual(len(result['regions']), 1)
        region = result['regions'][0]
        hidden = slice(760 - region['x0'], 840 - region['x0'])
        self.assertGreater(region['inferred'][hidden].mean(), 0.8)
        self.assertLess(region['inferred'].mean(), 0.35)
        expected = (surface + thickness + PARAMS['base_margin_samples'])[760:840]
        # connected at the level of its neighbours, not pulled up to the layers inside the ice
        self.assertLess(np.median(np.abs(region['bottom'][hidden] - expected)), 25)

    def test_raised_ground_with_a_fading_return_and_no_interface_is_not_ice(self):
        raw, _, _ = radargram(mound=None, terrace=(600, 1000))
        self.assertEqual(icebody.propose_icebody(raw)['regions'], [])

    def test_small_arrays_are_rejected(self):
        with self.assertRaises(ValueError):
            icebody.propose_icebody(np.ones((100, 100), np.float32))


class HelperTests(unittest.TestCase):
    def test_tracker_follows_the_cheapest_smooth_path_and_needs_an_allowed_row_everywhere(self):
        cost = np.zeros((40, 12))
        rows = np.r_[np.full(6, 10), np.full(6, 14)]
        cost[rows, np.arange(12)] = -1.
        cost[30, 5] = -1.5                                   # an isolated better value far away is not worth the detour
        allowed = np.ones(cost.shape, bool)
        np.testing.assert_array_equal(icebody.track_base(cost, allowed), rows)
        allowed[:, 3] = False
        with self.assertRaises(ValueError):
            icebody.track_base(cost, allowed)

    def test_flanks_are_followed_to_the_foot_but_gentle_slopes_are_not(self):
        surface = np.r_[np.full(40, 2600), np.linspace(2600, 2300, 30), np.full(40, 2300),
                        np.linspace(2300, 2600, 30), np.full(40, 2600)].astype(int)
        ice = np.zeros(len(surface), bool)
        ice[75:105] = True                                   # evidence only on the summit plateau
        grown = icebody.extend_to_foot(ice, surface)
        self.assertEqual(icebody._runs(grown), [(40, 140)])
        gentle = np.r_[np.full(60, 2300), np.linspace(2300, 2330, 60), np.full(60, 2330)].astype(int)
        ice = np.zeros(len(gentle), bool)
        ice[20:60] = True
        self.assertEqual(icebody._runs(icebody.extend_to_foot(ice, gentle)), [(20, 60)])

    def test_troughs_join_bodies_only_while_the_ground_stays_covered(self):
        surface = np.r_[np.full(10, 2600), np.full(30, 2300), np.full(8, 2450), np.full(30, 2300), np.full(10, 2600)]
        ice = np.zeros(len(surface), bool)
        ice[9:40] = ice[48:79] = True
        self.assertEqual(icebody._runs(icebody.merge_across_troughs(ice, surface)), [(9, 79)])
        surface[40:48] = 2595                                # the trough now reaches the ground level
        self.assertEqual(len(icebody._runs(icebody.merge_across_troughs(ice, surface))), 2)

    def test_ground_level_needs_real_ground_lower_than_the_body(self):
        surface = np.r_[np.full(20, 2600), np.full(30, 2300), np.full(3, 2580), np.full(30, 2320)]
        ice = np.r_[np.zeros(20, bool), np.ones(30, bool), np.zeros(3, bool), np.ones(30, bool)]
        usable = np.ones(len(ice), bool)
        self.assertEqual(icebody.ground_level(surface, ice, usable, 19, -1, 2300.), (2600., True))
        self.assertEqual(icebody.ground_level(surface, ice, usable, 50, 1, 2300.), (2580., True))    # trough floor
        self.assertEqual(icebody.ground_level(surface, ice, usable, 82, 1, 2300.), (None, False))    # track ends on ice
        self.assertEqual(icebody.ground_level(surface, ice, usable, 19, -1, 2590.), (None, True))    # not lower than the body

    def test_free_space_resampling_keeps_the_mean_and_compresses_depth(self):
        aligned = np.ones((1400, 3), np.float32)
        aligned[352:356, 1] = 9.
        below = icebody.to_free_space(aligned)
        self.assertEqual(below.shape, (int(1400 / INDEX), 3))
        np.testing.assert_allclose(below[:, 0], 1.)
        self.assertEqual(int(np.argmax(below[:, 1])), int(352 / INDEX))
        self.assertAlmostEqual(float((below[:, 1] - 1).sum() * INDEX), 32., places=6)


if __name__ == '__main__':
    unittest.main()
