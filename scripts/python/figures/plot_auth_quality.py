"""Generate Figure 2: 3-panel Quality vs. Authenticity figure (B&W or color)."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from Image_Authenticity_prediction.main.Utils.paper_style import (
    PAPER_DATA_DIR,
    PAPER_FIGURES_DIR,
    add_panel_label,
    load_paper_parquet,
    paper_style_context,
    save_paper_figure,
    style_clean_axis,
)

logger = logging.getLogger(__name__)


def _extract_columns(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-image Quality mean, Authenticity mean, and z-scored Authenticity SD."""
    if {"quality_mean_raw", "authenticity_mean_raw", "authenticity_sd_z"}.issubset(
        df.columns
    ):
        work = df[df["cohort"] == "kept"] if "cohort" in df.columns else df
        return (
            work["quality_mean_raw"].to_numpy(dtype=float),
            work["authenticity_mean_raw"].to_numpy(dtype=float),
            work["authenticity_sd_z"].to_numpy(dtype=float),
        )
    if {"Q_mean", "A_mean", "A_sd_z"}.issubset(df.columns):
        return (
            df["Q_mean"].to_numpy(dtype=float),
            df["A_mean"].to_numpy(dtype=float),
            df["A_sd_z"].to_numpy(dtype=float),
        )
    raise KeyError(
        "Input DataFrame must contain (quality_mean_raw, authenticity_mean_raw, "
        "authenticity_sd_z) or (Q_mean, A_mean, A_sd_z)."
    )


def plot_auth_quality(
    per_image_df: pd.DataFrame,
    outpath: Path,
    *,
    bw: bool = True,
    formats: Sequence[str] = ("pdf",),
    dpi: int = 300,
) -> list[Path]:
    """Create and save the 3-panel Quality vs. Authenticity figure.

    Args:
        per_image_df: DataFrame from ``dataset_per_image_ratings.parquet`` or
            legacy per-image CSV.
        outpath: Destination path for the output figure.
        bw: If True, render in black-and-white / grayscale.
        formats: Output file formats.
        dpi: Resolution for saved outputs.

    Returns:
        List of written output paths.
    """
    quality_mean, auth_mean, auth_sd = _extract_columns(per_image_df)

    mask_12 = np.isfinite(quality_mean) & np.isfinite(auth_mean)
    mask_23 = np.isfinite(auth_mean) & np.isfinite(auth_sd)

    qm_12, am_12 = quality_mean[mask_12], auth_mean[mask_12]
    am_23, asd_23 = auth_mean[mask_23], auth_sd[mask_23]

    with paper_style_context(font_size=9.0):
        fig, axes = plt.subplots(
            1,
            3,
            figsize=(8.4, 2.4),
            constrained_layout=True,
        )
        fig.set_constrained_layout_pads(wspace=0.06, hspace=0.02)

        ax = axes[0]
        bins = np.linspace(
            float(min(qm_12.min(), am_12.min())),
            float(max(qm_12.max(), am_12.max())),
            21,
        )
        q_hist, _ = np.histogram(qm_12, bins=bins, density=True)
        a_hist, _ = np.histogram(am_12, bins=bins, density=True)
        centers = 0.5 * (bins[:-1] + bins[1:])

        line_kwargs_q: dict[str, object] = {
            "linewidth": 1.8,
            "linestyle": "-",
            "label": "Quality",
            "color": "black" if bw else "#0072B2",
        }
        line_kwargs_a: dict[str, object] = {
            "linewidth": 1.8,
            "linestyle": "--",
            "label": "Authenticity",
            "color": "0.4" if bw else "#D55E00",
        }

        ax.plot(centers, q_hist, **line_kwargs_q)
        ax.plot(centers, a_hist, **line_kwargs_a)
        ax.set_xlabel("Per-image mean rating", fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.legend(frameon=False, fontsize=8, handlelength=2)
        style_clean_axis(ax, tick_labelsize=8.0)
        add_panel_label(ax, "A")

        vmin, vmax = 2, 18
        cmap = "Greys" if bw else "Blues"

        ax = axes[1]
        hb1 = ax.hexbin(
            am_12, qm_12, gridsize=25, cmap=cmap, mincnt=1, vmin=vmin, vmax=vmax
        )
        r_12, _ = pearsonr(am_12, qm_12)
        ax.set_xlabel("Authenticity", fontsize=9)
        ax.set_ylabel("Quality", fontsize=9)
        ax.text(
            0.05,
            0.95,
            f"$r = {r_12:.2f}$",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
        )
        style_clean_axis(ax, tick_labelsize=8.0)
        add_panel_label(ax, "B")

        ax = axes[2]
        ax.hexbin(am_23, asd_23, gridsize=25, cmap=cmap, mincnt=1, vmin=vmin, vmax=vmax)
        r_23, _ = pearsonr(am_23, asd_23)
        ax.set_xlabel("Authenticity", fontsize=9)
        ax.set_ylabel("Authenticity SD", fontsize=9)
        ax.text(
            0.05,
            0.95,
            f"$r = {r_23:.2f}$",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
        )
        style_clean_axis(ax, tick_labelsize=8.0)
        add_panel_label(ax, "C")

        cbar = fig.colorbar(hb1, ax=axes, location="right", pad=0.01)
        cbar.set_label("Density", fontsize=8)
        cbar.ax.tick_params(labelsize=7)

        return save_paper_figure(fig, outpath, formats=formats, dpi=dpi)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and generate Figure 2."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PAPER_DATA_DIR,
        help="Directory holding dataset_per_image_ratings.parquet.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional CSV override instead of reading Parquet.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PAPER_FIGURES_DIR / "figure_auth_quality_bw.pdf",
        help="Output path.",
    )
    color_group = parser.add_mutually_exclusive_group()
    color_group.add_argument(
        "--bw",
        dest="bw",
        action="store_true",
        help="Render in grayscale (default).",
    )
    color_group.add_argument(
        "--color",
        dest="bw",
        action="store_false",
        help="Render in color.",
    )
    parser.set_defaults(bw=True)
    parser.add_argument("--formats", nargs="+", default=["pdf"])
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    if args.input is not None:
        per_image_df = pd.read_csv(args.input)
    else:
        per_image_df = load_paper_parquet(
            "dataset_per_image_ratings", data_dir=args.data_dir
        )
    plot_auth_quality(
        per_image_df, args.output, bw=args.bw, formats=args.formats, dpi=args.dpi
    )


if __name__ == "__main__":
    main()
