# Acceptance gates

Pass criteria for a denoising model, as implemented in `roi_training/acceptance.py`
(`gate2`, `gate3_fidelity`). They replace an earlier single criterion, "retention of flat
layers of at least 80% at every strength" (kept as `gate2_v1` to recompute old results).

## Why two tiers

The old criterion had three problems.

1. **Flat layers only.** A filter that averages along the track keeps a flat layer
   untouched, so running means 9 to 33 samples wide all passed. Most real layers are
   steeper than 0.1 rows per column.
2. **No reference.** It did not say what the simplest method achieves under the same
   conditions. The earlier baseline "kept more" mainly because it removed little noise.
3. **Nothing checked the method itself.** That the correction breaks down for
   `alpha = 0.5` was only found afterwards.

The criteria are therefore split in two. Tier 1 asks whether the model has a hard defect.
Tier 2 asks whether the strength of layers is preserved. Wherever possible a number is
compared with the **running mean of 9 samples along the track**: it is the simplest
usable method, and a model should not be worse.

Weak layers are tested at realistic inclinations: slopes 0, 0.1, 0.3 and 0.6 rows per
column at strengths +10%, +30% and +100% of the local background, 12 cases in each of
the three block classes (weak signal, clear layering, pure noise). Two quantities:

- **Peak kept**: excess left within 0.75 rows of the layer line / injected excess.
- **Visibility change**: (contrast of the layer / fluctuation of its surroundings) after
  processing divided by the same before. Above 1 means easier to see. Used on pure-noise
  blocks only; inside the ice the surroundings contain real layers, and wiping those out
  would also raise the number.

## Rules for both tiers

- The checkpoint judged is the one selected on validation loss, with 8 inference passes,
  on the fixed blocks `splits/acceptance_samples_v2.json`. Snapshots are not picked after
  looking at acceptance results.
- **Borderline.** A row fails only if its mean is outside the limit by more than two
  standard errors. Within two standard errors it is reported as borderline and counts as
  passed. For comparisons with the running mean the two standard errors are combined.
- The test split is evaluated once, after gate 3.

## Tier 1: hard defects (gate 2)

| # | Requirement | Measured as | Reason |
|---|---|---|---|
| 1.1 | Validation error not below its floor | Training log. For `alpha = 1` the floor is half the power of the added speckle; otherwise added power / (1 + alpha^2) | Below it, the network has recognised the added noise |
| 1.2 | The network cannot tell the two noises apart | Share of the added speckle removed is at most the allowed share + 0.01 (0.50 for `alpha = 1`); on pure-noise blocks the shares removed of added and native noise differ by at most 0.02 | This is what fails for `alpha = 0.5` (0.25 against 0.20) |
| 1.3 | Brightness unchanged | Output / input mean of the three block classes and of every local-brightness bin with at least 100 cells within 1.00 +/- 0.03 | No darkening, no brightening |
| 1.4 | No negative power, no amplification | No negative output samples; the highest retention over all strengths at most 110% | The baseline had negative samples; `alpha = 0.5` amplified strong layers to 120-147% |
| 1.5 | Clear layers survive | Layers two and three times the background keep at least 80% (within 3 rows of the layer line), all block classes | |
| 1.6 | Real noise reduction | Output fluctuation on pure-noise blocks at most 0.19 | Not worse than the running mean |
| 1.7 | Layers buried in noise become easier to see | Visibility change in all 12 pure-noise cases not below that of the running mean | Otherwise the running mean would do |

## Tier 2: fidelity (part of gate 3)

| # | Requirement | Measured as |
|---|---|---|
| 2.1 | Weak layers are not attenuated further | In all 36 cases the peak kept is at most 10 percentage points below the running mean |
| 2.2 | Relative strength is preserved | For each block class and slope, the peak kept of the +10% and of the +100% layer differ by at most 15 percentage points (12 rows) |
| 2.3 | Neighbouring layers stay apart | Separation of two layers 6 rows apart at least 0.85 |

Gate 3 = tier 1 and tier 2. The running mean passes every row by construction, so a model
also has to be clearly better than it somewhere to be worth using.

## Current results

Measured on the 180 fixed validation blocks.

| Method | Tier 1 | Tier 2 |
|---|---|---|
| Noisier2Noise, `alpha = 1`, 40 epochs | **passed**: 35 of 39 rows pass, 4 borderline | failed: 42 of 49 rows fail, 2 borderline |
| Noisier2Noise, `alpha = 0.5`, 8 epochs | failed: 16 rows (validation floor 1, noise shares 4, amplification 3, visibility 8) | failed: 41 rows |
| Running mean, 9 samples | passes (it is the reference) | passes |
| Earlier ROI baseline | failed: 17 rows (brightness 6, negative values and amplification 2, noise reduction 1, visibility 8); 1.1 and 1.2 not applicable | failed: 23 rows |

Borderline rows of the `alpha = 1` model:

- mean ratio of the layered blocks, 0.969 +/- 0.002 (limit 0.97);
- brightness bins at 2.3-4.5 times the noise floor, 0.969 +/- 0.002, and above 4.5 times, 0.970 +/- 0.006;
- visibility of the steepest and weakest layer in pure noise (slope 0.6, +10%): x1.76 +/- 0.05 against x1.82 for the running mean.

Across the saved epochs the mean ratio of the layered blocks moves between 0.95 and 0.98,
so passing that row at epoch 40 is partly luck.

Where tier 2 fails:

- 2.1: 31 of 36 rows. Weak layers (+10%, +30%) keep 0.09-0.49 of their peak; the running
  mean keeps 0.66-1.00.
- 2.2: 10 of 12 rows. At the same slope the +10% and the +100% layer differ by 0.14-0.77.
- 2.3: separation 0.41.

## What this means

The `alpha = 1` model has no hard defect. The method holds, brightness is essentially
unchanged, there are no negative values and no amplification, clear layers survive, the
noise is strongly reduced, and layers buried in noise are easier to see than after a
running mean.

It does not preserve the strength of layers. Weak layers keep 10-50% of their peak and
clear ones 50-90%, so two layers that differed by a factor of 10 may differ by 15 to 60
afterwards. **The output can be used to find layers; it should not be used to compare how
strong they are.** If tier 2 still fails after the controlled experiments, this sentence
goes into the conclusions and the test-split results are reported as they are.

## Not covered

- Short layers are not part of the gates. The old target was 0.85 for a 32-column
  segment; the model reaches 0.65, the running mean 0.93.
- Slopes are tested up to 0.6 rows per column only.
- There is no reliable measure of how visible a weak layer is inside the ice.
- All numbers refer to synthetic layers (1.5 rows thick, straight). They are not
  measurements on real reflectors.

## Running it

```powershell
python -m roi_training.acceptance run --manifest runs/roi_icebody_v1_data/manifest.json --samples splits/acceptance_samples_v2.json --out_dir outputs/<new directory> --n2n name=<run directory>/checkpoints/best_n2n.pth --n2n_passes 8 --device cuda
```

Both tiers are written to the end of `comparison.md` and to `summary.json` (`gate2`,
`gate3_fidelity`). The unprocessed input and the running mean are measured in every run,
so the reference always comes from the same blocks. Add
`--roi_v1 best_roi=runs/roi_v1_baseline/checkpoints/best_roi.pth` to include the earlier
baseline in the same table.
