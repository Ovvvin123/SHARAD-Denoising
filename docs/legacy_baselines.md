# Earlier baselines

Two pipelines came before the Noisier2Noise one. Their code is still in the repository
because the current pipeline reuses parts of it (the PDS reader, the U-Net, the ROI
exports) and because the old checkpoints are kept for comparison.

## 1. Surface-aligned reflection band (v2)

Scripts in the repository root.

- `data_process.py` reads the PDS3 labels and `.IMG` files (little-endian 32-bit
  `PC_REAL`), picks the surface echo in every column, subtracts the mean of the bottom
  10% of the image and cuts out the band from 5 to 180 samples below the surface
  (175 rows), aligned on the surface.
- `check_npz_stats.py` and `split_dataset.py` check the samples and split them by track
  (2,216 / 475 / 475 tracks).
- `dataset.py` and `train_unet.py` train the residual U-Net on pairs made by adding
  bottom-band noise to the band: `input = reflection + alpha * 5 * noise`, with `alpha`
  between 0.5 and 1.5, a clipped `log1p` normalization and a masked Smooth L1 loss.
- `infer_full_image.py` and `project_denoised_to_rgram.py` run sliding-window inference
  on whole bands and put the result back at its place in the radargram.
- `run_pipeline.py` runs all of this in one go (160 epochs) into its own run directory.
- `infer_whole_rgram.py` applies such a checkpoint to a whole radargram. This is far
  outside what the network was trained on and was only tried out of curiosity.

```powershell
python run_pipeline.py --run_dir runs/sharad_v2_160 --epochs 160 --batch_size 8 --num_workers 2
python run_pipeline.py --run_dir runs/sharad_v2_160 --resume
```

An early run of this pipeline reached a validation PSNR of 45.46 dB (MAE 0.0033) at epoch
47. That number measures how well the injected noise is removed again, in the normalized
domain and against a target that is itself noisy. It does not say how much of the native
noise is removed.

## 2. Full-depth ROI baseline (`roi_training.train`)

- Trains on the whole depth of the layered region instead of a fixed band, using regions
  exported by `roi_editor` and the same track split.
- One reversible signed `asinh` transform for all tracks, fitted on the training split,
  with no clipping.
- Patches are drawn in turn from the shallow, middle and deep third of each region.
  The loss is a weighted Smooth L1: weight 1 inside detected regions, 0.3 where the region
  was bridged, 0.1 for valid context outside it.
- The best checkpoint is chosen on the mean of the three depth strata.

```powershell
python -m roi_training.prepare --out_dir runs/roi_v1_data
python -m roi_training.train --manifest runs/roi_v1_data/manifest.json --out_dir runs/roi_v1_baseline --epochs 40 --device cuda
python -m roi_training.infer --checkpoint runs/roi_v1_baseline/checkpoints/best_roi.pth --out_dir outputs/roi_v1_native_preview --split val --limit 3 --device cuda
python -m roi_training.evaluate --checkpoint runs/roi_v1_baseline/checkpoints/best_roi.pth --out_dir outputs/roi_v1_test_evaluation --split test --device cuda
```

## Why both were replaced

Measured with the acceptance tests on native (not artificially corrupted) radargrams, the
ROI baseline

- darkens the background: the output mean is 88% of the input in weak-signal blocks and
  61% in pure-noise blocks;
- treats layers by strength: a layer 10% above its background keeps 63% of its excess,
  one twice as bright as the background comes out amplified (110%);
- produces negative power in 0.5% of pure-noise samples;
- removes little noise: the fluctuation on pure-noise blocks drops from 0.50 to 0.27.

The causes are in the recipe, not in the network or the training time:

| | Noisier2Noise needs | Both baselines did |
|---|---|---|
| Added noise | same distribution as the native noise | additive noise of a fixed size, while the native noise scales with brightness |
| Strength | at most that of the native noise | 2.5 to 7.5 times stronger, random per sample |
| Domain | one in which the noise is additive | noise added in power, then a non-linear transform |
| Loss | L2 (conditional mean) | Smooth L1, which is closer to a median and biased low for skewed speckle |
| Inference | add noise, then correct | the observation was passed through directly |

Passing the observation straight through a network trained on noisier inputs is known to
over-smooth; the Noisier2Noise paper says so explicitly. The current pipeline fixes these
five points and leaves the network as it was. See [n2n_plan.md](n2n_plan.md).
