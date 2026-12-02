"""Structure-guided enhancement: crest detection, the brighten-and-denoise-again loop and its figure."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from roi_training import enhance_sed as sed


def column_image(profile, columns=6):
    return np.repeat(np.asarray(profile, dtype=np.float64)[:, None], columns, axis=1)


class CrestTests(unittest.TestCase):
    def test_only_maxima_that_stand_out_enough_count(self):
        rows = np.arange(60.)
        profile = -40 + 3 * np.exp(-0.5 * ((rows - 20) / 2) ** 2) + 0.5 * np.exp(-0.5 * ((rows - 45) / 2) ** 2)
        found = sed.crests(column_image(profile), prominence=1.)
        self.assertEqual(np.flatnonzero(found[:, 0]).tolist(), [20])              # 3 dB counts, 0.5 dB does not
        self.assertTrue((found == found[:, :1]).all())
        self.assertEqual(np.flatnonzero(sed.crests(column_image(profile), prominence=.3)[:, 0]).tolist(), [20, 45])
        self.assertFalse(sed.crests(column_image(np.linspace(-45, -30, 60))).any())  # a ramp has no crest

    def test_columns_are_judged_alone_and_missing_samples_never_count(self):
        image = np.full((40, 3), -40.)
        image[10, 0] = image[25, 2] = -35.
        found = sed.crests(image)
        self.assertEqual([np.flatnonzero(found[:, c]).tolist() for c in range(3)], [[10], [], [25]])
        image[9:12, 0] = np.nan                                                    # the crest itself is missing
        image[20, 2] = np.nan                                                      # a gap beside the other crest
        found = sed.crests(image)
        self.assertEqual([np.flatnonzero(found[:, c]).tolist() for c in range(3)], [[], [], [25]])
        self.assertFalse(sed.crests(np.full((5, 5), np.nan)).any())


class EnhanceTests(unittest.TestCase):
    def setUp(self):
        rows = np.arange(60.)
        self.db = column_image(-40 + 3 * np.exp(-0.5 * ((rows - 20) / 2) ** 2))
        self.power = 10 ** (self.db / 10)

    def test_crests_are_brightened_in_the_input_once_per_round(self):
        calls = []

        def unchanged(power):
            calls.append(power.copy())
            return power.copy()
        out, record = sed.enhance(unchanged, self.power, rounds=2, strength=.02, prominence=1.)
        self.assertEqual(len(calls), 3)                                           # one plain pass and two rounds
        np.testing.assert_allclose(record['denoised'], self.power)
        self.assertEqual(np.unique(record['boosts'][20]).tolist(), [2])
        self.assertEqual(int(record['boosts'].sum()), 2 * self.power.shape[1])     # nothing but the crest row
        peak_db = self.db[20, 0]                                                  # -37 dB; +2% of 37 dB, twice
        expected = peak_db + .02 * abs(peak_db)
        expected += .02 * abs(expected)
        np.testing.assert_allclose(sed.decibel(out[20]), expected, atol=1e-9)
        np.testing.assert_allclose(np.delete(out, 20, axis=0), np.delete(self.power, 20, axis=0))
        self.assertGreater(out[20, 0], self.power[20, 0])                          # brighter, never darker

    def test_no_crest_means_no_change_and_unusable_samples_are_left_alone(self):
        flat = np.full((30, 4), 1e-4)
        out, record = sed.enhance(lambda power: power.copy(), flat, rounds=3)
        np.testing.assert_array_equal(out, flat)
        self.assertEqual(int(record['boosts'].sum()), 0)
        usable = np.ones(self.power.shape, bool)
        usable[:, 0] = False
        out, record = sed.enhance(lambda power: power.copy(), self.power, rounds=1, usable=usable)
        np.testing.assert_array_equal(out[:, 0], self.power[:, 0])
        self.assertGreater(out[20, 1], self.power[20, 1])

    def test_block_version_treats_every_image_of_a_stack_on_its_own(self):
        seeds = []

        def base(stack, seed):
            seeds.append(seed)
            return stack.copy()
        stack = np.stack([self.power, np.full(self.power.shape, 1e-4), self.power * 2])
        out = sed.block_enhancer(base, rounds=2)(stack, 7)
        self.assertEqual(seeds, [7, 7, 7])                                        # the same speckle in every pass
        single, _ = sed.enhance(lambda power: power.copy(), self.power, rounds=2)
        np.testing.assert_allclose(out[0], single)
        np.testing.assert_array_equal(out[1], stack[1])                           # no crest, no change
        self.assertGreater(out[2, 20, 0], stack[2, 20, 0])
        np.testing.assert_allclose(stack[0], self.power)                          # the caller's stack is not altered
        shares = sed.crest_statistics(base, [self.power, np.full(self.power.shape, 1e-4)], [1, 2])
        self.assertAlmostEqual(shares[0], 1 / 60)
        self.assertEqual(shares[1], 0.)

    def test_figure_is_pixel_exact_with_four_panels(self):
        raw = self.power.astype(np.float32).repeat(20, axis=1)                     # 60 x 120
        out, record = sed.enhance(lambda power: power.copy(), raw, rounds=1)
        observed = np.ones(raw.shape, bool)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'figure.png'
            display = sed.enhancement_figure(path, raw, record['denoised'], out, observed, observed, 'heading', origin=(100, 2000))
            from matplotlib import image as mpl_image
            pixels = mpl_image.imread(path)
            self.assertEqual(list(pixels.shape[1::-1]), display['image_size'])
            self.assertEqual(display['image_size'][1], 96 + 4 * 60 + 3 * 62 + 86)
            top = 96 + 3 * (60 + 62)                                              # fourth panel: orange where brightened
            self.assertGreater(pixels[top + 20, 170 + 5, 0], pixels[top + 20, 170 + 5, 2])
            self.assertAlmostEqual(float(pixels[top + 5, 170 + 5, 0]), float(pixels[top + 5, 170 + 5, 2]), delta=.03)
            with self.assertRaises(ValueError):
                sed.enhancement_figure(path, raw, record['denoised'], out, observed, np.zeros(raw.shape, bool), 'heading')


if __name__ == '__main__':
    unittest.main()
