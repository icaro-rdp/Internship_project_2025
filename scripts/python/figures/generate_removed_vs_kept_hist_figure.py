"""Generate Appendix Figure A.1: authenticity distributions for kept vs. removed images."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Image_Authenticity_prediction.main.Utils.paper_style import (
    PAPER_DATA_DIR,
    PAPER_FIGURES_DIR,
    load_paper_parquet,
    paper_style_context,
    save_paper_figure,
)

logger = logging.getLogger(__name__)

DEFAULT_FILE_STEM = "hist_per_image_means_removed_vs_kept_density"


def plot_removed_vs_kept_density(
    ratings_df: pd.DataFrame,
    output_base: Path,
    *,
    bw: bool = False,
    bins: int = 30,
    formats: Sequence[str] = ("pdf",),
    dpi: int = 600,
) -> list[Path]:
    """Render overlaid density histograms of raw per-image authenticity means.

    Args:
        ratings_df: DataFrame from ``dataset_per_image_ratings.parquet`` with
            ``cohort`` (``"kept"`` / ``"removed"``) and ``authenticity_mean_raw``.
        output_base: Output file path (extension replaced per format).
        bw: If True, render in grayscale instead of blue/orange.
        bins: Number of histogram bins across the combined range.
        formats: Output file formats (default: ``("pdf",)``).
        dpi: Resolution for saved outputs.

    Returns:
        List of written figure paths.
    """
    kept_vals = ratings_df.loc[
        ratings_df["cohort"] == "kept", "authenticity_mean_raw"
    ].to_numpy(dtype=float)
    removed_vals = ratings_df.loc[
        ratings_df["cohort"] == "removed", "authenticity_mean_raw"
    ].to_numpy(dtype=float)

    kept_vals = kept_vals[np.isfinite(kept_vals)]
    removed_vals = removed_vals[np.isfinite(removed_vals)]
    if kept_vals.size == 0 or removed_vals.size == 0:
        raise ValueError("Both 'kept' and 'removed' cohorts must be non-empty.")

    bin_edges = np.linspace(
        float(min(kept_vals.min(), removed_vals.min())),
        float(max(kept_vals.max(), removed_vals.max())),
        bins + 1,
    )

    kept_color = "0.35" if bw else "#3B82C4"
    removed_color = "0.70" if bw else "#FF8C26"

    with paper_style_context(font_size=9.0, hide_top_right_spines=False):
        fig, ax = plt.subplots(figsize=(5.0, 3.6))
        ax.hist(
            kept_vals,
            bins=bin_edges,
            density=True,
            alpha=0.60,
            color=kept_color,
            label="Kept images",
        )
        ax.hist(
            removed_vals,
            bins=bin_edges,
            density=True,
            alpha=0.60,
            color=removed_color,
            label="Removed images",
        )
        ax.set_xlabel("Authenticity", fontsize=9.5)
        ax.set_ylabel("Density", fontsize=9.5)
        ax.tick_params(axis="both", labelsize=8.5)
        ax.legend(loc="upper right", frameon=True, fontsize=8.5)
        fig.tight_layout()
        return save_paper_figure(fig, output_base, formats=formats, dpi=dpi)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PAPER_DATA_DIR,
        help="Directory containing dataset_per_image_ratings.parquet.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PAPER_FIGURES_DIR,
        help="Output directory for the generated figure.",
    )
    parser.add_argument(
        "--file-stem",
        type=str,
        default=DEFAULT_FILE_STEM,
        help="Output filename stem.",
    )
    parser.add_argument("--bw", action="store_true", help="Render in grayscale.")
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["pdf"],
        help="Output formats (e.g. pdf png).",
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    ratings_df = load_paper_parquet("dataset_per_image_ratings", data_dir=args.data_dir)
    plot_removed_vs_kept_density(
        ratings_df,
        args.output_dir / args.file_stem,
        bw=args.bw,
        formats=args.formats,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
