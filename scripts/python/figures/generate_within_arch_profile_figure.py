"""Generate Figure 4: 2-panel (Spatial IoU + Pearson Correlation) consistency profile."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from Image_Authenticity_prediction.main.Utils.paper_style import (
    ARCH_DISPLAY_NAMES,
    ARCH_ORDER_BY_PERFORMANCE,
    ARCH_SHORT_NAMES,
    METHOD_STYLES_BW,
    METHOD_STYLES_COLOR,
    PAPER_DATA_DIR,
    PAPER_FIGURES_DIR,
    SLATE_AXIS,
    SLATE_DIVIDER,
    SLATE_GRID,
    SLATE_TEXT_DARK,
    SLATE_TEXT_MID,
    MethodVisualStyle,
    load_paper_parquet,
    paper_style_context,
    save_paper_figure,
)

logger = logging.getLogger(__name__)

ARCHITECTURES_BY_PERFORMANCE: tuple[str, ...] = tuple(
    ARCH_DISPLAY_NAMES[k] for k in ARCH_ORDER_BY_PERFORMANCE
)
SHORT_LABELS_BY_DISPLAY: dict[str, str] = {
    ARCH_DISPLAY_NAMES[k]: ARCH_SHORT_NAMES[k] for k in ARCH_ORDER_BY_PERFORMANCE
}
METHODS: tuple[str, ...] = ("Grad-CAM", "MPM", "LIME")
IOU_KEYS: tuple[str, ...] = ("iou5", "iou15", "iou25")
DEFAULT_TEST_IMAGE_COUNT: int = 273
DEFAULT_FILE_STEM = "within_arch_consistency_profiles_bw"


def load_within_arch_data_from_parquet(
    data_dir: Path = PAPER_DATA_DIR,
) -> dict[str, dict[str, dict[str, tuple[float, float]]]]:
    """Load within-architecture (mean, sd_all) summaries keyed by display name."""
    df = load_paper_parquet("exp2_within_arch_consistency", data_dir=data_dir)
    nested: dict[str, dict[str, dict[str, tuple[float, float]]]] = {}
    for _, row in df.iterrows():
        arch_disp = str(row["display_name"])
        method = str(row["method"])
        metric = str(row["metric"])
        nested.setdefault(arch_disp, {}).setdefault(method, {})[metric] = (
            float(row["mean"]),
            float(row["sd_all"]),
        )
    return nested


def _extract_means_and_sems(
    summary_pairs: Sequence[tuple[float, float]],
    sem_divisor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Unpack (mean, sd) pairs into mean and SEM arrays."""
    means, sds = np.transpose(summary_pairs)
    return np.asarray(means, dtype=float), np.asarray(sds, dtype=float) / sem_divisor


def _plot_iou_panel(
    ax: plt.Axes,
    architecture: str,
    within_data: Mapping[str, Mapping[str, Mapping[str, tuple[float, float]]]],
    sem_divisor: float,
    show_y: bool,
    show_x: bool,
    styles: Mapping[str, MethodVisualStyle] = METHOD_STYLES_BW,
) -> None:
    """Render one architecture's 3-line IoU (5%, 15%, 25%) panel with +/-1 SEM bars."""
    x_iou = np.array([0.0, 1.0, 2.0])
    arch_data = within_data[architecture]

    for method in METHODS:
        style = styles[method]
        means, sems = _extract_means_and_sems(
            [arch_data[method][key] for key in IOU_KEYS],
            sem_divisor=sem_divisor,
        )
        ax.errorbar(
            x_iou + style.dodge_x,
            means,
            yerr=sems,
            color=style.color,
            marker=style.marker,
            linestyle=style.linestyle,
            markersize=3.1,
            markeredgecolor="white",
            markeredgewidth=0.45,
            linewidth=0.85,
            elinewidth=0.8,
            capsize=2.0,
            capthick=0.75,
            alpha=0.95,
            zorder=3,
        )

    ax.set_xlim(-0.34, 2.34)
    ax.set_xticks(x_iou)
    if show_x:
        ax.set_xticklabels(["5%", "15%", "25%"], fontsize=6.8, color=SLATE_TEXT_MID)
        ax.tick_params(axis="x", length=2.2, width=0.7, color=SLATE_AXIS, pad=2.5)
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis="x", length=0)

    ax.set_ylim(0.32, 1.03)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    if show_y:
        ax.tick_params(
            axis="y", labelsize=7.7, colors=SLATE_TEXT_MID, length=2.5, width=0.75
        )
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)

    ax.grid(axis="y", linestyle=":", linewidth=0.55, color=SLATE_GRID, zorder=0)
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(SLATE_AXIS)
    ax.spines["bottom"].set_linewidth(0.8)
    if show_y:
        ax.spines["left"].set_color(SLATE_AXIS)
        ax.spines["left"].set_linewidth(0.8)
    else:
        ax.spines["left"].set_visible(False)

    ax.set_title(
        SHORT_LABELS_BY_DISPLAY[architecture],
        loc="left",
        fontsize=7.8,
        fontweight="bold",
        color=SLATE_TEXT_DARK,
        pad=9,
    )


def _plot_legend_card(
    ax: plt.Axes,
    styles: Mapping[str, MethodVisualStyle] = METHOD_STYLES_BW,
) -> None:
    """Render the XAI Method legend card in the 8th slot of Panel A."""
    ax.axis("off")
    handles = [
        mlines.Line2D(
            [],
            [],
            color=styles[method].color,
            marker=styles[method].marker,
            linestyle=styles[method].linestyle,
            markersize=4.5,
            markeredgecolor="white",
            markeredgewidth=0.5,
            linewidth=1.8,
            label=method,
        )
        for method in METHODS
    ]
    legend = ax.legend(
        handles=handles,
        loc="center",
        title="XAI Method",
        title_fontsize=7.3,
        frameon=True,
        fancybox=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E0",
        framealpha=1.0,
        borderpad=0.75,
        labelspacing=0.55,
        handlelength=1.35,
        handletextpad=0.55,
        fontsize=7.1,
    )
    legend.get_title().set_fontweight("bold")
    legend.get_title().set_color(SLATE_TEXT_DARK)
    legend.get_frame().set_linewidth(0.75)


def _plot_pearson_panel(
    ax: plt.Axes,
    architectures: Sequence[str],
    within_data: Mapping[str, Mapping[str, Mapping[str, tuple[float, float]]]],
    sem_divisor: float,
    styles: Mapping[str, MethodVisualStyle] = METHOD_STYLES_BW,
) -> None:
    """Render Panel B (Pearson Correlation horizontal dot-and-SEM strip)."""
    y_pos = np.arange(len(architectures))
    for row_idx in range(1, len(architectures), 2):
        ax.axhspan(row_idx - 0.5, row_idx + 0.5, color="#F4F6F9", zorder=0, lw=0)

    for method in METHODS:
        style = styles[method]
        means, sems = _extract_means_and_sems(
            [within_data[arch][method]["corr"] for arch in architectures],
            sem_divisor=sem_divisor,
        )
        ax.errorbar(
            means,
            y_pos + style.dodge_y,
            xerr=sems,
            fmt=style.marker,
            color=style.color,
            markersize=3.3,
            markeredgecolor="white",
            markeredgewidth=0.5,
            elinewidth=1.1,
            capsize=2.1,
            capthick=0.95,
            alpha=0.95,
            zorder=3,
        )

    ax.grid(axis="x", linestyle=":", linewidth=0.55, color=SLATE_GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(0.70, 1.018)
    ax.set_xticks([0.7, 0.8, 0.9, 1.0])
    ax.set_xticklabels(["0.7", "0.8", "0.9", "1.0"])
    ax.tick_params(
        axis="x",
        labelsize=7.7,
        colors=SLATE_TEXT_MID,
        length=2.5,
        width=0.75,
        pad=3,
    )

    display_labels = [SHORT_LABELS_BY_DISPLAY[arch] for arch in architectures]
    ax.set_ylim(len(architectures) - 0.5, -0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        display_labels, fontsize=7.7, color=SLATE_TEXT_DARK, fontweight="bold"
    )
    ax.tick_params(axis="y", length=0, pad=6)

    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(SLATE_AXIS)
    ax.spines["bottom"].set_linewidth(0.8)


def _add_figure_annotations(
    fig: plt.Figure,
    axes_a: Sequence[plt.Axes],
    ax_b: plt.Axes,
) -> None:
    """Add aligned section headers, axis labels, and central vertical divider."""
    fig.canvas.draw()
    pos_tl = axes_a[0].get_position()
    pos_tr = axes_a[3].get_position()
    pos_bl = axes_a[4].get_position()
    pos_br_plot = axes_a[6].get_position()
    pos_b = ax_b.get_position()

    renderer = fig.canvas.get_renderer()
    inv_fig = fig.transFigure.inverted()
    b_labels_left_x = min(
        inv_fig.transform(label.get_window_extent(renderer))[0][0]
        for label in ax_b.get_yticklabels()
    )
    sep_x = 0.5 * (pos_tr.x1 + b_labels_left_x)
    header_y = pos_b.y1 + 0.082

    fig.text(
        pos_tl.x0,
        header_y,
        "A  Spatial IoU",
        ha="left",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=SLATE_TEXT_DARK,
    )
    fig.text(
        b_labels_left_x,
        header_y,
        "B  Pearson Correlation",
        ha="left",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=SLATE_TEXT_DARK,
    )
    fig.text(
        pos_tl.x0 - 0.050,
        0.5 * (pos_bl.y0 + pos_tl.y1),
        "Spatial IoU (mean ± 1 SEM)",
        va="center",
        ha="center",
        rotation="vertical",
        fontsize=8.4,
        color=SLATE_TEXT_MID,
    )

    bottom_label_y = pos_bl.y0 - 0.082
    fig.text(
        0.5 * (pos_bl.x0 + pos_br_plot.x1),
        bottom_label_y,
        "Top-p% saliency threshold",
        ha="center",
        va="top",
        fontsize=8.4,
        color=SLATE_TEXT_MID,
    )
    fig.text(
        0.5 * (pos_b.x0 + pos_b.x1),
        bottom_label_y,
        "Pearson Correlation (mean ± 1 SEM)",
        ha="center",
        va="top",
        fontsize=8.4,
        color=SLATE_TEXT_MID,
    )

    fig.add_artist(
        mlines.Line2D(
            [sep_x, sep_x],
            [pos_bl.y0, header_y + 0.030],
            transform=fig.transFigure,
            color=SLATE_DIVIDER,
            linewidth=1.2,
        )
    )


def render_within_arch_profile_figure(
    output_dir: Path,
    within_data: Mapping[str, Mapping[str, Mapping[str, tuple[float, float]]]]
    | None = None,
    data_dir: Path = PAPER_DATA_DIR,
    file_stem: str = DEFAULT_FILE_STEM,
    architectures: Sequence[str] = ARCHITECTURES_BY_PERFORMANCE,
    n_samples: int = DEFAULT_TEST_IMAGE_COUNT,
    dpi: int = 600,
    bw: bool = True,
    formats: Sequence[str] = ("pdf",),
) -> list[Path]:
    """Render Panel A (7 Spatial IoU sub-panels) + Panel B (Pearson Correlation)."""
    resolved_data = (
        within_data
        if within_data is not None
        else load_within_arch_data_from_parquet(data_dir=data_dir)
    )
    styles = METHOD_STYLES_BW if bw else METHOD_STYLES_COLOR
    sem_divisor = float(np.sqrt(n_samples))

    sns.set_theme(style="white")
    with paper_style_context(font_size=8.4, hide_top_right_spines=False):
        fig = plt.figure(figsize=(8.4, 4.45), facecolor="white")
        outer = fig.add_gridspec(
            1,
            2,
            width_ratios=[2.50, 1.0],
            wspace=0.58,
            left=0.08,
            right=0.88,
            top=0.88,
            bottom=0.13,
        )

        inner_a = outer[0].subgridspec(2, 4, wspace=0.26, hspace=0.48)
        axes_a = [
            fig.add_subplot(inner_a[row, col]) for row in range(2) for col in range(4)
        ]

        for idx, arch in enumerate(architectures):
            is_first_col = idx % 4 == 0
            _plot_iou_panel(
                axes_a[idx],
                architecture=arch,
                within_data=resolved_data,
                sem_divisor=sem_divisor,
                show_y=is_first_col,
                show_x=is_first_col,
                styles=styles,
            )

        _plot_legend_card(axes_a[-1], styles=styles)

        ax_b = fig.add_subplot(outer[1])
        _plot_pearson_panel(
            ax_b,
            architectures=architectures,
            within_data=resolved_data,
            sem_divisor=sem_divisor,
            styles=styles,
        )
        _add_figure_annotations(fig, axes_a=axes_a, ax_b=ax_b)

        return save_paper_figure(
            fig, output_dir / file_stem, formats=formats, dpi=dpi, pad_inches=0.07
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PAPER_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=PAPER_FIGURES_DIR)
    parser.add_argument("--file-stem", type=str, default=None)
    parser.add_argument("--n-samples", type=int, default=DEFAULT_TEST_IMAGE_COUNT)
    parser.add_argument("--dpi", type=int, default=600)
    color_group = parser.add_mutually_exclusive_group()
    color_group.add_argument("--bw", dest="bw", action="store_true")
    color_group.add_argument("--color", dest="bw", action="store_false")
    parser.set_defaults(bw=True)
    parser.add_argument("--formats", nargs="+", default=["pdf"])
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    args = parse_args(argv)
    stem = args.file_stem or (
        "within_arch_consistency_profiles_bw"
        if args.bw
        else "within_arch_consistency_profiles"
    )
    render_within_arch_profile_figure(
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        file_stem=stem,
        n_samples=args.n_samples,
        dpi=args.dpi,
        bw=args.bw,
        formats=args.formats,
    )


if __name__ == "__main__":
    main()
