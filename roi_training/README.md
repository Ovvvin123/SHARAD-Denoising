# roi_training

Training, inference and evaluation on ice-body regions of SHARAD radargrams. Run everything
from the repository root. Every command writes to a new directory and refuses to overwrite
an existing one.

| Module | Purpose |
|---|---|
| `prepare.py`, `preflight.py` | Freeze which regions are used (manifest) and check that they load |
| `speckle.py` | Measured speckle from the bottom band of each track |
| `dataset_n2n.py`, `train_n2n.py`, `curves_n2n.py` | Log-domain Noisier2Noise training |
| `infer_n2n.py` | Inference: add noise, correct, average |
| `acceptance.py`, `acceptance_trend.py`, `acceptance_reference.py` | Acceptance tests with injected layers |
| `enhance_sed.py` | Optional display enhancement around the denoiser |
| `dataset.py`, `train.py`, `infer.py`, `evaluate.py`, `analyze_*.py` | Earlier ROI baseline, see [docs/legacy_baselines.md](../docs/legacy_baselines.md) |

## 1. Manifest

```powershell
python -m roi_training.prepare --batch_root outputs/roi_icebody_batch --manual_root outputs/roi_icebody_annotations --out_dir runs/roi_icebody_v1_data
python -m roi_training.preflight --manifest runs/roi_icebody_v1_data/manifest.json --out outputs/roi_icebody_v1_qa/preflight.json
```

`prepare` reads the masks exported by `roi_editor` (a manual edit of a track takes
precedence over the automatic mask) and the track split, and writes `manifest.json`. The
manifest pins the selected files by size, time stamp and hash; all later steps check it.
After editing a mask, prepare a new manifest in a new directory.

Always pass `--manual_root`: the default points at the annotations of the older mask.

The manifest used for the results in this repository has 1,881 tracks and 2,204 regions
(training 1,317 / 1,539, validation 281 / 330, test 283 / 335).

## 2. Measured speckle

```powershell
python -m roi_training.speckle qc --manifest runs/roi_icebody_v1_data/manifest.json --out_dir runs/n2n_speckle_v1 --workers 6
python -m roi_training.speckle figure --manifest runs/roi_icebody_v1_data/manifest.json --track S_05007501 --out outputs/<new directory>/S_05007501.png
```

The bottom 10% of the rows of a track is divided by its along-track level `F` (a 65-column
running mean), and the logarithm is centred: `M0 = ln(b / F) - c`. `F` only normalises the
noise sample; the radar data are not rescaled.

Cells that are not a sample of the native noise are masked:

- missing samples and zero fill (at or below 1e-7);
- dim stripes: columns below half the usual level of the track;
- 32 columns on either side of a data gap or dim stripe (the fill fades in over about 24
  columns, with a log fluctuation of 0.65-0.75 instead of 0.50);
- 32 columns at both ends of the track;
- bright anomalies: 8 x 8 windows whose mean exceeds twice the level, plus 8 cells around;
- cells close to an ice-body region.

`qc` writes `speckle_table.json` (parameters, the constant `c` computed from passing
training tracks, and which track supplies whose speckle), `speckle_qc.csv`, `summary.md`
and `histograms.png`. A track passes when `c` is between -0.14 and -0.11, the log
fluctuation between 0.49 and 0.55, and its band can supply one complete 176 x 256 block.
A track that fails borrows the speckle of a passing track in the same split.

```python
from roi_training import speckle
table = speckle.load_table('runs/n2n_speckle_v1/speckle_table.json', manifest_path)
field = speckle.read_speckle(record_of[speckle.noise_track(table, track_id)])
values, valid, crop = speckle.sample_block(field, (176, 256), rng, need=roi_patch)
```

`sample_block` returns one contiguous block, never flipped or rescaled, because vertically
adjacent speckle samples are strongly correlated (about 0.82).

## 3. Training

```text
Y = ln(P / 1e-4)            target: the observation (still noisy)
Z = Y + alpha * M0          input: one more block of measured speckle, alpha = 1
f(Z) = Z - net(Z)           residual U-Net
loss = sum(w * (f(Z) - Y)^2) / sum(w)
```

Patches are 176 x 256, drawn in turn from the shallow, middle and deep third of each
region; 10,000 patches per epoch, batch size 4, learning rate 1e-4. The loss weight `w` is
1 inside the region, 0.3 where a region was bridged and 0.1 for valid context outside it.
Samples at or below 1e-7 and columns in or near a data gap or dim stripe get no weight.

Store the speckle masks once (deriving them takes three times as long as loading the rest
of a record), check the inputs, then train:

```powershell
python -m roi_training.dataset_n2n fields --manifest runs/roi_icebody_v1_data/manifest.json --table runs/n2n_speckle_v1/speckle_table.json --out_dir runs/n2n_speckle_v1_fields --workers 6
python -m roi_training.dataset_n2n audit --manifest runs/roi_icebody_v1_data/manifest.json --table runs/n2n_speckle_v1/speckle_table.json --fields runs/n2n_speckle_v1_fields --out outputs/<new directory>/audit.json
python -m roi_training.train_n2n --manifest runs/roi_icebody_v1_data/manifest.json --speckle_table runs/n2n_speckle_v1/speckle_table.json --speckle_fields runs/n2n_speckle_v1_fields --out_dir runs/n2n_log_a1_e40 --epochs 40 --save_every 4 --device cuda --num_workers 4
python -m roi_training.curves_n2n --run_dir runs/n2n_log_a1_e40 --out_dir outputs/<new directory>
```

- Resume with `--resume <run>/checkpoints/last_n2n.pth` and otherwise identical arguments.
- `best_n2n.pth` is selected on the mean MSE of the three depth strata.
- `--save_every N` keeps a snapshot every N epochs for acceptance tests over time.
- `contract.json` stores the hashes of the manifest, the speckle table and 18 source
  files. Inference and resume refuse to run when one of them differs, so do not edit
  `speckle.py`, `dataset_n2n.py`, `train_n2n.py` or the baseline modules while a
  checkpoint trained with them is still in use.

Three columns of `train_log.csv` matter:

| Column | Meaning |
|---|---|
| `val_selection_loss` | MSE between `f(Z)` and the observation, mean of the three depth strata |
| `val_selection_identity_mse` | MSE of doing nothing, i.e. the power of the added speckle, about 0.25 |
| `val_selection_clean_mse` | `4 * (loss - identity / 2)`: error of one corrected pass against the unseen clean signal |

The last one needs no clean image, only that the added and the native speckle have the
same distribution, and it holds for `alpha = 1` only. Under the same assumption the
validation loss cannot fall below half of the identity MSE (about 0.126). If it does,
`val_below_noise_bound` is set: the network can tell which noise was added, and the
speckle module has to be checked.

**Use `alpha = 1`.** Other values can be set, but with `alpha = 0.5` the network did learn
to separate the two noises and the corrected output amplified strong layers by 20-47%.

## 4. Inference

```text
per pass:   Z = Y + alpha * M0
            X_k = ((1 + alpha^2) * f(Z) - Z) / alpha^2
average:    X = mean_k X_k            K = 8 by default
to power:   x = 1e-4 * exp(X - c)
```

```powershell
python -m roi_training.infer_n2n run --checkpoint runs/n2n_log_a1_e40/checkpoints/best_n2n.pth --tracks S_00598101 S_00523601 --out_dir outputs/<new directory> --passes 8 --device cuda
```

Whole regions are processed with 176 x 256 windows at half overlap and Hann weights. Every
window of every pass draws its own contiguous speckle block. A pixel is averaged only over
the windows and passes in which measured speckle was actually added to it; where there is
no observation or no estimate the output is NaN.

Per region the command writes a three-panel PNG (observation, denoised, and
`10*log10(observation / denoised)`, one pixel per sample), an NPZ with the arrays and
masks, and `summary.json`. Only validation tracks are accepted. The six tracks used for
comparison figures are fixed in `splits/n2n_comparison_tracks_v1.json`; the list was made
before any result on them existed.

The removed part should look like pure speckle: mean ratio about 1, mean log ratio about
`c` (so the dB panel averages about -0.5 dB, not 0), log spread about 0.50.

The output is an estimate of the power without speckle, under the assumption that the
bottom band represents the noise inside the ice.

## 5. Acceptance tests

`acceptance.py` treats any method as a function `fn(stack, seed) -> stack` on power
blocks and measures it on fixed validation blocks. The criteria are in
[docs/acceptance_gates.md](../docs/acceptance_gates.md).

```powershell
python -m roi_training.acceptance select --manifest runs/roi_icebody_v1_data/manifest.json --out splits/acceptance_samples_v2.json --speckle_table runs/n2n_speckle_v1/speckle_table.json --speckle_fields runs/n2n_speckle_v1_fields
python -m roi_training.acceptance run --manifest runs/roi_icebody_v1_data/manifest.json --samples splits/acceptance_samples_v2.json --out_dir outputs/<new directory> --n2n n2n=runs/n2n_log_a1_e40/checkpoints/best_n2n.pth --n2n_passes 8 --device cuda
```

- `splits/acceptance_samples_v2.json` holds 60 weak-signal, 60 layered and 60 pure-noise
  blocks from 65 validation tracks, with position, seed and content hash of each block.
  It is already in the repository; `select` is only needed for a new manifest. Numbers
  from different sample files cannot be compared.
- The unprocessed input and a 9-sample running mean are always measured as references.
  `--boxcar WIDTH` adds running means of other widths, `--roi_v1 name=checkpoint` the
  earlier baseline.
- With `--n2n` the report ends with the two gate tables for the first model given.
- The speckle added to acceptance blocks comes from 24 validation tracks that contribute
  no block themselves, and all variants of a block see the same speckle.
- Output: `summary.json`, `per_block.json`, `comparison.md` (in Chinese) and `retention.png`.

Over the epochs of one run, and against running means of different widths:

```powershell
python -m roi_training.acceptance_trend --runs_dir outputs/<directory with one acceptance run per epoch> --out_dir outputs/<new directory>
python -m roi_training.acceptance_reference --line outputs/<acceptance run with --boxcar widths> --point outputs/<acceptance run>:n2n --out_dir outputs/<new directory>
```

`splits/acceptance_review88.json` holds 88 blocks that were first measured by separate
scripts; gate 1 checks that `acceptance.py` reproduces those numbers. The `import-review`
command that built this file needs the raw results of those scripts, which are not part of
the repository.

## 6. Display enhancement

`enhance_sed.py` puts the denoiser inside the structure-enhancement loop of Fang and Zhang:
denoise, find layer crests in the result (local maxima along depth with a prominence of at
least 1 dB), brighten the input slightly at those samples, denoise again; two rounds.

```powershell
python -m roi_training.enhance_sed run --checkpoint runs/n2n_log_a1_e40/checkpoints/best_n2n.pth --tracks S_00598101 --out_dir outputs/<new directory>
```

This adds gain where a crest was found. Layer strengths change, and noise mistaken for a
layer is strengthened as well, so the result is saved separately from the denoised power
and is for display only. Do not lower the prominence: at 0.5 dB false layers appear in
pure noise.
