"""Generate the 3-panel Quality vs. Authenticity figure (color or B&W)."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def plot_auth_quality(
    per_image_df: pd.DataFrame,
    outpath: Path,
    *,
    bw: bool = False,
) -> None:
    """Create and save the 3-panel Quality vs. Authenticity figure.

    Args:
        per_image_df: DataFrame with ``Q_mean``, ``A_mean``, and ``A_sd_z`` columns.
        outpath: Destination path for the output PDF.
        bw: If True, render in black-and-white / grayscale.
    """
    quality_mean = per_image_df["Q_mean"].to_numpy()
    auth_mean = per_image_df["A_mean"].to_numpy()
    auth_sd = per_image_df["A_sd_z"].to_numpy()

    mask_12 = np.isfinite(quality_mean) & np.isfinite(auth_mean)
    mask_23 = np.isfinite(auth_mean) & np.isfinite(auth_sd)

    qm_12, am_12 = quality_mean[mask_12], auth_mean[mask_12]
    am_23, asd_23 = auth_mean[mask_23], auth_sd[mask_23]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(8.4, 2.4),
        constrained_layout=True,
    )
    fig.set_constrained_layout_pads(wspace=0.06, hspace=0.02)

    # Panel A: Density histograms (per-image means)
    ax = axes[0]
    bins = np.linspace(min(qm_12.min(), am_12.min()), max(qm_12.max(), am_12.max()), 21)
    q_hist, _ = np.histogram(qm_12, bins=bins, density=True)
    a_hist, _ = np.histogram(am_12, bins=bins, density=True)
    centers = 0.5 * (bins[:-1] + bins[1:])

    line_kwargs_q: dict[str, object] = {
        "linewidth": 1.8,
        "linestyle": "-",
        "label": "Quality",
    }
    line_kwargs_a: dict[str, object] = {
        "linewidth": 1.8,
        "linestyle": "--",
        "label": "Authenticity",
    }
    if bw:
        line_kwargs_q["color"] = "black"
        line_kwargs_a["color"] = "0.4"

    ax.plot(centers, q_hist, **line_kwargs_q)
    ax.plot(centers, a_hist, **line_kwargs_a)
    ax.set_xlabel("Per-image mean rating", fontsize=9)
    ax.set_ylabel("Density", fontsize=9)
    ax.legend(frameon=False, fontsize=8, handlelength=2)
    ax.tick_params(axis="both", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.text(
        -0.15,
        1.05,
        "A",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
    )

    vmin, vmax = 2, 18
    cmap = "Greys" if bw else "Blues"

    # Panel B: Hexbin — Authenticity vs Quality
    ax = axes[1]
    hb1 = ax.hexbin(
        am_12, qm_12, gridsize=25, cmap=cmap, mincnt=1, vmin=vmin, vmax=vmax
    )
    r_12, _ = pearsonr(am_12, qm_12)
    ax.set_xlabel("Authenticity", fontsize=9)
    ax.set_ylabel("Quality", fontsize=9)
    ax.text(
        0.05, 0.95, f"$r = {r_12:.2f}$", transform=ax.transAxes, fontsize=8, va="top"
    )
    ax.tick_params(axis="both", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.text(
        -0.15,
        1.05,
        "B",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
    )

    # Panel C: Hexbin — Authenticity mean vs SD
    ax = axes[2]
    ax.hexbin(am_23, asd_23, gridsize=25, cmap=cmap, mincnt=1, vmin=vmin, vmax=vmax)
    r_23, _ = pearsonr(am_23, asd_23)
    ax.set_xlabel("Authenticity", fontsize=9)
    ax.set_ylabel("Authenticity SD", fontsize=9)
    ax.text(
        0.05, 0.95, f"$r = {r_23:.2f}$", transform=ax.transAxes, fontsize=8, va="top"
    )
    ax.tick_params(axis="both", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.text(
        -0.15,
        1.05,
        "C",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
    )

    # Single shared colorbar
    cbar = fig.colorbar(hb1, ax=axes, location="right", pad=0.01)
    cbar.set_label("Density", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    """Parse CLI arguments and generate the figure."""
    parser = argparse.ArgumentParser(
        description="Plot Quality vs. Authenticity figure."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Path to per_image_df CSV."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figure_auth_quality_bw.pdf"),
        help="Output PDF path.",
    )
    parser.add_argument("--bw", action="store_true", help="Render in black-and-white.")
    args = parser.parse_args()

    per_image_df = pd.read_csv(args.input)
    plot_auth_quality(per_image_df, args.output, bw=args.bw)


if __name__ == "__main__":
    main()
