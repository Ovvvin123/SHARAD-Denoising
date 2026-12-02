# Noisier2Noise rework: plan and status

The first two pipelines (see [legacy_baselines.md](legacy_baselines.md)) removed weak layers
and darkened the background when applied to real radargrams. This note records how the
pipeline was rebuilt, in which order, and where it stands. Step numbers are referred to
from the code.

## Idea

Keep the U-Net, the ROI data and the track split. Change how noise is added, where the
training happens, and how inference is done, so that the recipe is a proper Noisier2Noise
([Moran et al., 2020](https://arxiv.org/abs/1910.11908)).

1. **Log domain.** Radar speckle scales with brightness. After a logarithm it is additive
   with a fixed size: inside the ice, from background level to 30 times above it, the log
   fluctuation between neighbouring columns stays at 0.50-0.53.

   ```text
   Y = ln(P / 1e-4)            1e-4 is one constant for all data, nothing is clipped
   ```

2. **Measured speckle.** The noise sample is the bottom 10% of the same track, divided by
   its smoothed along-track level `F`:

   ```text
   M0 = ln(b / F) - c,   c = E[ln(b / F)]
   ```

   Over all tracks `c` is about -0.12 and the spread of `M0` about 0.50, the same as the
   fluctuation measured inside the ice.

3. **Noisier input, same strength.** `Z = Y + alpha * M0` with `alpha = 1`. In power this
   multiplies the observation by one more sample of speckle.

4. **L2 loss.** The network sees `Z`, the target is `Y`, the output is `f(Z) = Z - net(Z)`.

5. **Inference: add noise, correct, average.**

   ```text
   X_k = ((1 + alpha^2) * f(Z) - Z) / alpha^2          for alpha = 1: 2 f(Z) - Z
   X   = mean over K passes with independent speckle   K = 8
   ```

6. **Back to power.** The mean of a logarithm is lower than the logarithm of the mean by
   `c`, so `x = 1e-4 * exp(X - c)`. Without this the output is about 12% too dark.

7. **An error estimate that needs no clean image.** For `alpha = 1`

   ```text
   MSE_clean = 4 * (MSE_val - sigma^2 / 2),   sigma^2 = power of the added speckle (about 0.25)
   ```

   which also gives a floor: a validation MSE below `sigma^2 / 2` is impossible unless the
   network can tell the added speckle from the native noise. That is used as an alarm.

Before any training I checked the recipe with a plain linear filter in place of the U-Net.
Retention of injected weak layers became nearly independent of their strength (78-89%)
and the background brightness returned to 1, at the cost of blurring dipping and
neighbouring layers, which is what the U-Net is there for.

## Steps

The work is split into nine steps with three gates. A gate that fails stops the work
until the cause is understood.

| Step | What | Output | Status |
|---|---|---|---|
| 0 | Freeze the existing state | frozen copy of the code and of the baseline run | done |
| 1 | Fixed acceptance tests | `roi_training/acceptance.py`, fixed blocks in `splits/` | done |
| *Gate 1* | *The tests reproduce earlier hand-made measurements* | | *passed* |
| 2 | Measured speckle per track | `roi_training/speckle.py`, per-track quality table | done |
| 3 | Log-domain training with L2 loss | `dataset_n2n.py`, `train_n2n.py`, 8-epoch pilot | done |
| 4 | Inference with correction | `infer_n2n.py` | done |
| *Gate 2* | *No hard defects (tier 1 of [acceptance_gates.md](acceptance_gates.md))* | | *passed by the 40-epoch model* |
| 5 | Full training and comparison | 40-epoch run, comparison with the baseline, running mean, Lee, BM3D | done, except the test split |
| 6 | Controlled experiments, one change at a time | one run directory each | not started |
| *Gate 3* | *Tier 1 and tier 2 (fidelity) pass; then the test split is evaluated once* | | *tier 2 fails* |
| 7 | Independent checks (optional): crossing tracks, geographic hold-out | | not started |
| 8 | Display enhancement and other follow-ups | `enhance_sed.py` | first trial done |

Rules that hold for every step:

- New functionality goes into new files. Checkpoints record the hash of the source files
  they depend on, and a changed file makes the old checkpoint unusable.
- Every experiment writes to a new directory.
- One change at a time.
- The test split is used once, at gate 3. Acceptance blocks and example tracks come from
  the validation split only.

## Notes on individual steps

**Step 1.** The tests were built before touching the training code, because the validation
loss could not show whether weak layers were being removed: two checkpoints whose loss
differed by 0.27% kept 59% and 74% of a weak layer.

**Step 2.** Not every cell of the bottom band is a noise sample. Zero-filled columns, dim
stripes, the 32 columns next to a data gap, both ends of the track and bright anomalies are
masked. With these masks every one of the 1,881 tracks has `c` between -0.14 and -0.11 and
a log spread between 0.49 and 0.55; eight tracks whose band is too narrow for a full patch
borrow the speckle of another track in the same split. Speckle is strongly correlated
between vertically adjacent samples (about 0.82), so blocks are always taken whole and
never flipped or resampled.

**Step 3.** Only four things differ from the baseline trainer: the transform, the added
noise, the loss and the logged numbers. Patch size, sampling, optimizer and the
zero-initialised output layer are unchanged.

**Gate 2.** The first version of this gate asked for at least 80% retention of flat
layers at every strength. Neither the pilot, more averaging passes, 40 epochs nor
`alpha = 0.5` met it. A reference line of running means of different widths then showed
that this criterion favours any filter that only averages along the track, and that most
real layers are inclined anyway. The gate was split into two tiers, both judged against
the 9-sample running mean; see [acceptance_gates.md](acceptance_gates.md).

**`alpha = 0.5`.** With weaker added noise the network learns to separate the added speckle
from the native noise (it removes 25% of the added speckle where the correction allows
20%). After the correction, strong layers come out amplified to 120-147% and two layers
6 rows apart are inverted. Only `alpha = 1` is used.

**Step 8.** `enhance_sed.py` wraps the denoiser in the structure-enhancement loop of Fang
and Zhang: find layer crests in the denoised image, brighten the input there a little,
denoise again. It changes layer strengths on purpose, so its output is stored separately
and is meant for display only.

## Open questions

- Why does the network attenuate weak layers even though the linear version of the same
  recipe does not? The first experiment for step 6 is surface-aligned processing.
- Slopes are only tested up to 0.6 rows per column; a noticeable share of real layers is
  steeper.
- Whether the bottom band represents the noise inside the ice is supported by matching
  statistics, but it remains an assumption.
