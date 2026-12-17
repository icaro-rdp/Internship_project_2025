"""Generate across-architecture explanation similarity and agreement multi-panel figures.

Renders 3-panel publication-ready comparison figures (Panel A: Grad-CAM,
Panel B: MPM, Panel C: LIME) of across-architecture prototype attribution
matrices from ``exp2_across_arch_similarity.parquet`` (or an optional legacy
comparison JSON).
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from Image_Authenticity_prediction.main.Utils.paper_style import (
    ARCH_MATRIX_NAMES,
    ARCH_ORDER_BETWEEN,
    PAPER_DATA_DIR,
    PAPER_FIGURES_DIR,
    load_paper_parquet,
    paper_style_context,
)

logger = logging.getLogger(__name__)

DEFAULT_MODELS: list[str] = list(ARCH_ORDER_BETWEEN)
MODEL_DISPLAY_NAMES: dict[str, str] = {
    **ARCH_MATRIX_NAMES,
    "clip": "CLIPViT",
}

METHODS: list[tuple[str, str, str]] = [
    ("gradcam", "Grad-CAM", "A"),
    ("mpm", "MPM", "B"),
    ("lime", "LIME", "C"),
]

DEFAULT_IOU_VMAX_OFFSET: float = 0.02

METRIC_CONFIGS: dict[str, dict[str, Any]] = {
    "correlation": {
        "vmin": -1.0,
        "vmax": 1.0,
        "cap_vmax": False,
        "cbar_label": "Similarity",
        "cmap": "coolwarm",
        "file_stem": "across_arch_explanation_similarity",
    },
    "top_percent_iou_15": {
        "vmin": 0.0,
        "vmax": 1.0,
        "cap_vmax": True,
        "cbar_label": "IoU @ 15%",
        "cmap": "coolwarm",
        "file_stem": "across_arch_explanation_iou_15",
    },
    "top_percent_iou_5": {
        "vmin": 0.0,
        "vmax": 1.0,
        "cap_vmax": True,
        "cbar_label": "IoU @ 5%",
        "cmap": "coolwarm",
        "file_stem": "across_arch_explanation_iou_5",
    },
    "top_percent_iou_25": {
        "vmin": 0.0,
        "vmax": 1.0,
        "cap_vmax": True,
        "cbar_label": "IoU @ 25%",
        "cmap": "coolwarm",
        "file_stem": "across_arch_explanation_iou_25",
    },
    "ssim": {
        "vmin": -1.0,
        "vmax": 1.0,
        "cap_vmax": False,
        "cbar_label": "SSIM",
        "cmap": "coolwarm",
        "file_stem": "across_arch_explanation_ssim",
    },
}


def load_metric_matrices_from_parquet(
    data_dir: Path = PAPER_DATA_DIR,
    metric: str = "correlation",
    models: Sequence[str] = DEFAULT_MODELS,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load pairwise metric matrices and SDs from ``exp2_across_arch_similarity.parquet``."""
    df = load_paper_parquet("exp2_across_arch_similarity", data_dir=data_dir)
    sub = df[df["metric"] == metric]
    if sub.empty:
        return {}, {}

    n_models = len(models)
    matrices: dict[str, np.ndarray] = {}
    std_matrices: dict[str, np.ndarray] = {}

    for method_key, _, _ in METHODS:
        m_sub = sub[sub["method"] == method_key]
        if m_sub.empty:
            continue
        mat = np.full((n_models, n_models), np.nan)
        std_mat = np.full((n_models, n_models), np.nan)
        for _, row in m_sub.iterrows():
            arch_a = str(row["arch_a"])
            arch_b = str(row["arch_b"])
            if arch_a in models and arch_b in models:
                pos_i = models.index(arch_a)
                pos_j = models.index(arch_b)
                mean_val = float(row["mean"])
                std_val = float(row["sd"])
                mat[pos_i, pos_j] = mat[pos_j, pos_i] = mean_val
                std_mat[pos_i, pos_j] = std_mat[pos_j, pos_i] = std_val
        matrices[method_key] = mat
        std_matrices[method_key] = std_mat

    return matrices, std_matrices


def load_metric_matrices(
    json_path: Path,
    metric: str = "correlation",
    models: Sequence[str] = DEFAULT_MODELS,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load pairwise metric matrices and standard deviations from comparison JSON."""
    if not json_path.exists():
        raise FileNotFoundError(f"Comparison JSON not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as file:
        data: dict[str, Any] = json.load(file)

    matrices: dict[str, np.ndarray] = {}
    std_matrices: dict[str, np.ndarray] = {}
    n_models = len(models)

    for method_key, _, _ in METHODS:
        full_key = f"{method_key}_between_model_architectures"
        if full_key not in data:
            logger.warning("Key %s not found in JSON, skipping", full_key)
            continue

        raw_models: list[str] = data[full_key]["models"]
        summary_dict = data[full_key].get("summary", {})
        if metric not in summary_dict:
            logger.warning(
                "Metric %s not found in %s summary, skipping", metric, full_key
            )
            continue

        metric_dict = summary_dict[metric]
        mat = np.full((n_models, n_models), np.nan)
        std_mat = np.full((n_models, n_models), np.nan)

        for pair, stats in metric_dict.items():
            if "_vs_" not in pair:
                continue
            idx_i, idx_j = map(int, pair.split("_vs_"))
            model_i = raw_models[idx_i]
            model_j = raw_models[idx_j]

            if model_i in models and model_j in models:
                pos_i = models.index(model_i)
                pos_j = models.index(model_j)
                mean_val = float(stats["mean"])
                std_val = float(stats.get("std", 0.0))
                mat[pos_i, pos_j] = mean_val
                mat[pos_j, pos_i] = mean_val
                std_mat[pos_i, pos_j] = std_val
                std_mat[pos_j, pos_i] = std_val

        matrices[method_key] = mat
        std_matrices[method_key] = std_mat

    return matrices, std_matrices


def load_correlation_matrices(
    json_path: Path,
    models: Sequence[str] = DEFAULT_MODELS,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load correlation matrices from JSON (wrapper for backward compatibility)."""
    return load_metric_matrices(json_path, metric="correlation", models=models)


def compute_capped_vmax(
    matrices: dict[str, np.ndarray],
    offset: float = DEFAULT_IOU_VMAX_OFFSET,
    upper_bound: float = 1.0,
) -> float:
    """Compute shared color scale cap as max displayed value across panels plus offset."""
    panel_maxima: list[float] = []
    for m_key, _, _ in METHODS:
        if m_key not in matrices:
            continue
        mat_slice = matrices[m_key][1:, :-1]
        mask = np.triu(np.ones_like(mat_slice, dtype=bool), k=1) | np.isnan(mat_slice)
        valid = mat_slice[~mask]
        if valid.size > 0:
            panel_maxima.append(float(np.max(valid)))

    if not panel_maxima:
        return upper_bound

    return min(upper_bound, max(panel_maxima) + offset)


def render_across_arch_similarity_figure(
    matrices: dict[str, np.ndarray],
    std_matrices: dict[str, np.ndarray] | None = None,
    models: Sequence[str] = DEFAULT_MODELS,
    output_pdf: Path | None = None,
    output_png: Path | None = None,
    include_std: bool = False,
    cbar_label: str = "Similarity",
    vmin: float = -1.0,
    vmax: float = 1.0,
    cmap: str = "coolwarm",
    dpi: int = 300,
) -> plt.Figure:
    """Render 3-panel across-architecture similarity figure with single colorbar."""
    display_names = [MODEL_DISPLAY_NAMES.get(m, m) for m in models]
    row_labels = display_names[1:]
    col_labels = display_names[:-1]

    with paper_style_context(font_size=9.0, hide_top_right_spines=False):
        fig = plt.figure(figsize=(14.0, 4.4), dpi=dpi)
        gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 0.045], wspace=0.20)

        for idx, (m_key, m_title, panel_letter) in enumerate(METHODS):
            if m_key not in matrices:
                continue

            ax = fig.add_subplot(gs[0, idx])
            mat_slice = matrices[m_key][1:, :-1]
            mask = np.triu(np.ones_like(mat_slice, dtype=bool), k=1) | np.isnan(
                mat_slice
            )

            std_slice = None
            if include_std and std_matrices and m_key in std_matrices:
                std_slice = std_matrices[m_key][1:, :-1]

            annot_grid = np.empty(mat_slice.shape, dtype=object)
            for r in range(mat_slice.shape[0]):
                for c in range(mat_slice.shape[1]):
                    if mask[r, c]:
                        annot_grid[r, c] = ""
                    else:
                        val = mat_slice[r, c]
                        text_val = f"{val:.2f}".replace("-", "−")
                        if std_slice is not None:
                            s_val = std_slice[r, c]
                            if not np.isnan(s_val):
                                text_val += f"\n±{s_val:.2f}"
                        annot_grid[r, c] = text_val

            is_last = idx == len(METHODS) - 1
            cbar_ax = fig.add_subplot(gs[0, 3]) if is_last else None

            cell_font_size = 7 if include_std else 8.5
            sns.heatmap(
                mat_slice,
                mask=mask,
                ax=ax,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                square=True,
                linewidths=0.6,
                linecolor="white",
                annot=annot_grid,
                fmt="",
                annot_kws={"size": cell_font_size, "weight": "medium"},
                cbar=is_last,
                cbar_ax=cbar_ax,
                xticklabels=col_labels,
                yticklabels=row_labels if idx == 0 else False,
            )

            ax.set_title(
                m_title,
                fontsize=11.0,
                pad=10,
                weight="bold",
            )
            ax.tick_params(axis="both", labelsize=8.5)
            ax.tick_params(axis="x", rotation=45)
            ax.tick_params(axis="y", rotation=0)

            ax.text(
                -0.10 if idx == 0 else -0.02,
                1.05,
                panel_letter,
                transform=ax.transAxes,
                fontsize=12,
                fontweight="bold",
                va="bottom",
            )

            if is_last and cbar_ax:
                cbar_ax.set_ylabel(cbar_label, fontsize=9.5, labelpad=8)
                cbar_ax.tick_params(labelsize=8.5)

        if output_pdf:
            output_pdf.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_pdf, format="pdf", bbox_inches="tight")
            logger.info("Saved vector PDF figure to %s", output_pdf)

        if output_png:
            output_png.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_png, format="png", dpi=dpi, bbox_inches="tight")
            logger.info("Saved raster PNG figure to %s", output_png)

        return fig


def generate_all_metric_panels(
    json_path: Path | None = None,
    output_dir: Path = PAPER_FIGURES_DIR / "across_arch_similarity",
    data_dir: Path = PAPER_DATA_DIR,
    metrics: Sequence[str] | None = None,
    include_std: bool = False,
    dpi: int = 300,
    iou_vmax_offset: float = DEFAULT_IOU_VMAX_OFFSET,
    write_png: bool = False,
    write_mean_only: bool = True,
    write_with_std: bool = True,
) -> list[Path]:
    """Generate across-architecture panel figures from Parquet (or JSON override)."""
    target_metrics = list(metrics) if metrics else list(METRIC_CONFIGS.keys())
    generated: list[Path] = []

    for metric_name in target_metrics:
        config = METRIC_CONFIGS.get(
            metric_name,
            {
                "vmin": 0.0,
                "vmax": 1.0,
                "cap_vmax": "iou" in metric_name.lower(),
                "cbar_label": metric_name,
                "cmap": "coolwarm",
                "file_stem": f"across_arch_explanation_{metric_name}",
            },
        )

        if json_path is not None:
            matrices, std_matrices = load_metric_matrices(
                json_path=json_path, metric=metric_name
            )
        else:
            matrices, std_matrices = load_metric_matrices_from_parquet(
                data_dir=data_dir, metric=metric_name
            )

        if not matrices:
            continue

        vmax = float(config["vmax"])
        if config.get("cap_vmax", False):
            vmax = compute_capped_vmax(
                matrices=matrices,
                offset=iou_vmax_offset,
                upper_bound=vmax,
            )

        file_stem = config["file_stem"]
        if write_mean_only:
            pdf_path = output_dir / f"{file_stem}.pdf"
            png_path = output_dir / f"{file_stem}.png" if write_png else None
            fig = render_across_arch_similarity_figure(
                matrices=matrices,
                std_matrices=std_matrices,
                output_pdf=pdf_path,
                output_png=png_path,
                include_std=include_std,
                cbar_label=config["cbar_label"],
                vmin=config["vmin"],
                vmax=vmax,
                cmap=config["cmap"],
                dpi=dpi,
            )
            plt.close(fig)
            generated.append(pdf_path)

        if write_with_std:
            std_pdf_path = output_dir / f"{file_stem}_with_std.pdf"
            std_png_path = (
                output_dir / f"{file_stem}_with_std.png" if write_png else None
            )
            fig_std = render_across_arch_similarity_figure(
                matrices=matrices,
                std_matrices=std_matrices,
                output_pdf=std_pdf_path,
                output_png=std_png_path,
                include_std=True,
                cbar_label=config["cbar_label"],
                vmin=config["vmin"],
                vmax=vmax,
                cmap=config["cmap"],
                dpi=dpi,
            )
            plt.close(fig_std)
            generated.append(std_pdf_path)

    iou_15_pdf = output_dir / "across_arch_explanation_iou_15.pdf"
    if write_mean_only and iou_15_pdf.exists():
        alias_pdf = output_dir / "across_arch_explanation_iou.pdf"
        alias_pdf.write_bytes(iou_15_pdf.read_bytes())
        if write_png:
            iou_15_png = output_dir / "across_arch_explanation_iou_15.png"
            if iou_15_png.exists():
                (output_dir / "across_arch_explanation_iou.png").write_bytes(
                    iou_15_png.read_bytes()
                )
        generated.append(alias_pdf)

    return generated


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for generating across-architecture similarity panels."""
    parser = argparse.ArgumentParser(
        description="Generate across-architecture explanation similarity and metric A/B/C panels.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PAPER_DATA_DIR,
        help="Directory holding exp2_across_arch_similarity.parquet",
    )
    parser.add_argument(
        "--json-path",
        type=Path,
        default=None,
        help="Optional legacy path to experiment_2b_comparison.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PAPER_FIGURES_DIR / "across_arch_similarity",
        help="Output directory for generated plots",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["all"],
        help="Metrics to plot ('all' or specific metric keys)",
    )
    parser.add_argument("--include-std", action="store_true")
    parser.add_argument("--write-png", action="store_true")
    parser.add_argument(
        "--paper-only",
        action="store_true",
        help="Write only the 4 PDFs referenced in the manuscript (Fig 5, A.4, A.5, A.6).",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--iou-vmax-offset",
        type=float,
        default=DEFAULT_IOU_VMAX_OFFSET,
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)

    if args.paper_only:
        specs = (
            ("correlation", True, False),
            ("correlation", False, True),
            ("top_percent_iou_5", False, True),
            ("top_percent_iou_25", False, True),
        )
        for metric_name, w_mean, w_std in specs:
            generate_all_metric_panels(
                json_path=args.json_path,
                output_dir=args.output_dir,
                data_dir=args.data_dir,
                metrics=[metric_name],
                include_std=args.include_std,
                dpi=args.dpi,
                iou_vmax_offset=args.iou_vmax_offset,
                write_png=args.write_png,
                write_mean_only=w_mean,
                write_with_std=w_std,
            )
    else:
        metrics = None if "all" in args.metrics else args.metrics
        generate_all_metric_panels(
            json_path=args.json_path,
            output_dir=args.output_dir,
            data_dir=args.data_dir,
            metrics=metrics,
            include_std=args.include_std,
            dpi=args.dpi,
            iou_vmax_offset=args.iou_vmax_offset,
            write_png=args.write_png,
        )


if __name__ == "__main__":
    main()
