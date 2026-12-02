# Denoising SHARAD radargrams with a Noisier2Noise U-Net

Self-supervised speckle reduction for radar sounder images of the Martian north polar
layered deposits. There is no clean radargram to learn from, so the network is trained
on the noisy observations themselves, using speckle measured in each radargram as the
noise model.

![Original, denoised and removed part of a validation track](docs/figures/example_S_00598101.png)

*A region of validation track S_00598101: observation, denoised power, and their ratio.
One image pixel per radar sample. The ratio should look like pure speckle, with no layers
left in it.*

## Background

[SHARAD](https://pds-geosciences.wustl.edu/missions/mro/sharad.htm) is the shallow radar
sounder on NASA's Mars Reconnaissance Orbiter. Over the polar caps it records stacks of
reflectors inside the ice, which are thought to follow changes in dust content. The deeper
and weaker reflectors are hard to follow because the images are covered in speckle.

Two things make this a difficult denoising problem:

- **No ground truth.** Every radargram is a single noisy observation of its ground track.
- **The noise is multiplicative.** Speckle scales with the signal, so a method that
  assumes additive noise of a fixed size treats bright and dark areas differently.

## Method

The pipeline follows Noisier2Noise ([Moran et al., 2020](https://arxiv.org/abs/1910.11908)):
add a second, independent sample of the same noise to the observation, train a network to
map the noisier image back to the observation, and correct for the extra noise at inference.

**Noise sample.** The bottom 10% of every radargram comes so late in the record that it is
assumed to contain noise only. Dividing it by its along-track level `F` gives unit-mean speckle. In the
log domain this speckle is additive and has a nearly constant spread (standard deviation
about 0.50) at every brightness, which is what Noisier2Noise needs.

```text
M0 = ln(b / F) - c          b: bottom-band power,  c = E[ln(b / F)], about -0.12
Y  = ln(P / 1e-4)           observation (target)
Z  = Y + alpha * M0         observation plus measured speckle (input), alpha = 1
loss = sum(w * (f(Z) - Y)^2) / sum(w)        f(Z) = Z - UNet(Z)
```

**Inference.** A network trained this way returns roughly the midpoint between its input
and the clean signal, so the observation cannot simply be passed through it. Each pass adds
speckle once more and extrapolates; `K = 8` passes with independent speckle are averaged:

```text
X_k = ((1 + alpha^2) * f(Z) - Z) / alpha^2
x   = 1e-4 * exp(mean_k(X_k) - c)            back to power
```

**Data.** Training patches (176 x 256) are drawn from the ice body only. A separate tool
(`roi_editor/`) proposes a mask from the surface down to the ice base for every track, and
a small browser app is used to review the masks and edit them where needed. Tracks whose
mask looked doubtful were dropped, leaving 1,881 of 3,166 tracks (1,317 / 281 / 283 for
training / validation / test, split by track).

**Model.** A residual U-Net (3 down-sampling stages, 32 base channels, GroupNorm) whose
output layer starts at zero, so the untrained network is the identity.

More detail: [roi_training/README.md](roi_training/README.md) (usage) and
[docs/n2n_plan.md](docs/n2n_plan.md) (why the pipeline looks the way it does).

## Evaluation without ground truth

PSNR against a noisy target says little about whether weak layers survive, so the
evaluation is built around controlled injections (`roi_training/acceptance.py`):

- 180 fixed blocks from validation tracks: 60 with weak signal, 60 with clear layering,
  60 of pure noise.
- A thin synthetic layer is multiplied into each block at several strengths (+10% to +200%
  of the local background), slopes, lengths and spacings. The block is processed with and
  without the layer and the two outputs are subtracted, which isolates how the method
  treats that layer.
- Reported per method: how much of the layer is retained, whether the mean brightness
  changes, how much the noise fluctuation drops, and whether the removed part looks like
  speckle.

Every method is a black box `power in -> power out`, so the network, a running mean, the
Lee filter and BM3D are measured by the same code on the same blocks. The pass criteria
are written down in [docs/acceptance_gates.md](docs/acceptance_gates.md).

## Results so far

Validation tracks only. The test split has not been evaluated; it is reserved for one final
run. Numbers below are for the weak-signal blocks, except noise reduction, which is measured
on the pure-noise blocks (input fluctuation std / mean = 0.50).

| Method | Noise reduction | Mean brightness | Flat layer +10% | Flat layer +100% | Dipping layer (0.6 rows/col) | Two layers 6 rows apart |
|---|---:|---:|---:|---:|---:|---:|
| No processing | 1.0x | 1.000 | 100% | 100% | 100% | 1.00 |
| Running mean, 9 samples along track | 2.6x | 1.000 | 100% | 100% | 67% | 1.00 |
| Lee filter 7 x 7 | 2.9x | 0.997 | 85% | 85% | 65% | 0.08 |
| Lee filter 61 x 61 | 14.8x | 1.003 | 46% | 51% | 51% | 0.47 |
| BM3D on dB image, sigma = 5 dB | 4.6x | 0.871 | 66% | 75% | 47% | 0.11 |
| Earlier baseline (additive noise, direct inference) | 1.9x | 0.882 | 63% | 110% | 98% | 0.89 |
| **Noisier2Noise U-Net (this repository)** | **16.6x** | 0.985 | 42% | 88% | 54% | 0.41 |

What works:

- The noise fluctuation on pure-noise blocks drops from 0.50 to 0.03, more than any
  filter setting I compared with.
- Mean brightness stays within about 3% in all three block classes and no output sample is
  negative. The earlier baseline darkened pure-noise blocks to 61% of their input level.
- Layers twice as bright as their background keep 82-98% of their excess.
- Layers injected into pure noise are easier to see after denoising than before, and no
  harder to see than after the running mean.

What does not work yet:

- **Weak layers are attenuated.** A layer 10% above its background keeps only 24-65% of
  its excess, depending on the block class.
- **Relative layer strength is not preserved.** Weak and strong layers lose different
  shares, so the output can be used to find layers but not to compare how strong they are.
- Two layers 6 rows apart are partly merged (separation 0.16-0.61 against 1.00 for the input).

The model passes the first acceptance tier (no hard defects: 35 of 39 checks pass, 4 are
borderline) and fails the second (fidelity of layer strength). Training longer does not fix
this: retention of weak layers peaks around epoch 8 of 40. Using less added noise
(`alpha = 0.5`) does not either, because the network then learns to tell the added speckle
from the native noise and the correction no longer holds.

Retention is measured on synthetic, straight layers. It shows how a method responds to a
known change in the image and is not a measurement on real reflectors.

### Next steps

1. Surface-aligned processing: shift every column so that the surface is flat, denoise,
   shift back. Most real layers dip, and the current tests show the network handles dipping
   layers worse than flat ones.
2. One controlled change at a time against the fidelity tier, each in its own run directory.
3. A single evaluation on the test split once the fidelity tier passes, or an honest report
   of where it does not.

## Repository layout

| Path | Contents |
|---|---|
| `roi_training/` | Current pipeline: speckle measurement, Noisier2Noise dataset / training / inference, acceptance tests |
| `roi_editor/` | Ice-body mask proposal, batch processing, and a local browser tool to review and edit masks |
| `data_process.py`, `dataset.py`, `model_unet.py`, `train_unet.py`, ... | First pipeline (surface-aligned reflection band, additive noise); the U-Net and the PDS reader are still used |
| `tests/`, `roi_editor/test_*.py` | Unit tests on small synthetic radargrams |
| `splits/` | Track-level train / validation / test split and the fixed acceptance blocks |
| `docs/` | Method notes, acceptance criteria, notes on the earlier baselines |

The earlier pipelines are described in [docs/legacy_baselines.md](docs/legacy_baselines.md).

## Getting started

```powershell
conda env create -f environment.yml
conda activate sharad-denoise
python -m unittest discover -s tests
```

The tests run on synthetic data and need neither the radargrams nor a GPU. Training
needs a CUDA GPU; the 40-epoch run took about 5.5 minutes per epoch on a laptop RTX 4060.

The radargrams are not part of this repository. They are the SHARAD US radargram products
(`*_RGRAM.IMG` with `.LBL` labels) from the
[PDS Geosciences Node](https://pds-geosciences.wustl.edu/missions/mro/sharad.htm);
the track IDs I used are listed in `splits/`. Put the files under `rgram/`.

The main steps, each of which writes to a new directory:

```powershell
# ice-body masks for all tracks, then a frozen training manifest
python -m roi_editor.batch_icebody run --out outputs/roi_icebody_batch --workers 6
python -m roi_editor.batch_icebody verify --batch-root outputs/roi_icebody_batch
python -m roi_training.prepare --batch_root outputs/roi_icebody_batch --manual_root outputs/roi_icebody_annotations --out_dir runs/roi_icebody_v1_data

# measured speckle per track
python -m roi_training.speckle qc --manifest runs/roi_icebody_v1_data/manifest.json --out_dir runs/n2n_speckle_v1
python -m roi_training.dataset_n2n fields --manifest runs/roi_icebody_v1_data/manifest.json --table runs/n2n_speckle_v1/speckle_table.json --out_dir runs/n2n_speckle_v1_fields

# training, inference on validation tracks, acceptance tests
python -m roi_training.train_n2n --manifest runs/roi_icebody_v1_data/manifest.json --speckle_table runs/n2n_speckle_v1/speckle_table.json --speckle_fields runs/n2n_speckle_v1_fields --out_dir runs/n2n_log_a1_e40 --epochs 40 --device cuda
python -m roi_training.infer_n2n run --checkpoint runs/n2n_log_a1_e40/checkpoints/best_n2n.pth --tracks S_00598101 --out_dir outputs/n2n_inference --device cuda
python -m roi_training.acceptance run --manifest runs/roi_icebody_v1_data/manifest.json --samples splits/acceptance_samples_v2.json --out_dir outputs/acceptance --n2n n2n=runs/n2n_log_a1_e40/checkpoints/best_n2n.pth --device cuda
```

A checkpoint records the SHA-256 of the source files, the manifest and the speckle table it
was trained with, and inference refuses to run if any of them has changed. This is why a
few source files keep their original formatting and comments.

## References

- Moran, N., Schmidt, D., Zhong, Y., Coady, P. (2020). [Noisier2Noise: Learning to Denoise from Unpaired Noisy Data](https://arxiv.org/abs/1910.11908). CVPR.
- Ronneberger, O., Fischer, P., Brox, T. (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597). MICCAI.
- Seu, R., et al. (2007). SHARAD sounding radar on the Mars Reconnaissance Orbiter. *Journal of Geophysical Research: Planets*, 112, E05S05.
- Lee, J.-S. (1980). Digital image enhancement and noise filtering by use of local statistics. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 2(2), 165-168.
- Dabov, K., Foi, A., Katkovnik, V., Egiazarian, K. (2007). Image denoising by sparse 3-D transform-domain collaborative filtering. *IEEE Transactions on Image Processing*, 16(8), 2080-2095.

## License

MIT, see [LICENSE](LICENSE). SHARAD data are provided by NASA's Planetary Data System.

Maintained by [Hang Ruan](https://github.com/Ovvvin123).
