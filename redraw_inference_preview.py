"""Redraw saved inference results with the dataset's added noise as the fourth panel.

The saved inference was run on the reflection without added noise, so the fourth
panel is only there for reference.
"""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw_preview(inference_path: Path, source_path: Path, output_path: Path):
    with np.load(inference_path, allow_pickle=False) as saved:
        source_file = str(saved["source_file"].item())
        track_id = str(saved["track_id"].item())
        reflection = saved["reflection_norm"]
        denoised = saved["denoised_norm"]
        predicted = saved["pred_noise_norm"]
        if source_path.name != source_file:
            raise ValueError(f"Expected source {source_file}, got {source_path.name}")
        with np.load(source_path, allow_pickle=False) as source:
            alpha = float(source["alpha"].item())
            added_noise = alpha * source["noise"].astype(np.float32)
            if added_noise.shape != reflection.shape:
                raise ValueError("Source noise and inference shapes do not match")
            np.testing.assert_allclose(
                source["noisy_reflection"],
                source["reflection"] + added_noise,
                rtol=1e-5, atol=1e-8,
                err_msg="Stored noisy_reflection does not match alpha * noise",
            )
            np.testing.assert_allclose(
                saved["reflection_raw"], source["reflection"],
                rtol=1e-5, atol=1e-8,
                err_msg="Saved inference input does not match source reflection",
            )

    panels = [
        (reflection, "Input reflection_norm", 0.0, 1.0),
        (denoised, "Denoised_norm", 0.0, 1.0),
        (predicted, "Predicted noise_norm", None, None),
        (added_noise, f"Dataset-added noise = alpha * noise (raw units; alpha={alpha:g})", None, None),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(14, 10))
    try:
        fig.suptitle(f"{track_id} | {source_file}", fontsize=12)
        for ax, (data, title, vmin, vmax) in zip(axes, panels):
            im = ax.imshow(data, cmap="gray", aspect="auto", vmin=vmin, vmax=vmax)
            ax.set(title=title, xlabel="sample", ylabel="line")
            bar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
            if ax is axes[-1]:
                bar.formatter.set_powerlimits((0, 0))
                bar.update_ticks()
        fig.text(
            0.5, 0.012,
            "Panel 4: noise used to construct dataset noisy_reflection; "
            "not added to the inference input shown in panel 1.",
            ha="center", fontsize=9, color="0.35",
        )
        fig.tight_layout(rect=(0, 0.035, 1, 0.97))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    finally:
        plt.close(fig)
    return alpha, added_noise.shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("radar_ai_dataset"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with np.load(args.inference, allow_pickle=False) as saved:
        source_path = args.data_dir / Path(str(saved["source_file"].item())).name
    output = args.output or (
        args.inference.parent.parent / "png" / f"{source_path.stem}_added_noise_preview.png"
    )
    alpha, shape = draw_preview(args.inference, source_path, output)
    print(f"Saved: {output.resolve()} (alpha={alpha:g}, noise shape={shape})")


if __name__ == "__main__":
    main()
