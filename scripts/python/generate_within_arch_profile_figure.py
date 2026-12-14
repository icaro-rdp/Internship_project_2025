"""Generate the 2-panel (Spatial IoU + Pearson Correlation) consistency profile figure.

Renders Panel A (2x4 small-multiples of Spatial IoU at 5%, 15%, and 25% across
all 7 architectures plus an XAI Method legend card) paired beside full-height
Panel B (Pearson Correlation across architectures), ordered by descending
predictive performance. Uses only the mean and SD summary values reported in
Tables 4-6, plotting mean ± 1 SEM across N = 273 test images (SEM = SD / sqrt(273)).
Exports both a 600 DPI TrueType vector PDF and a 600 DPI PNG.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)


class MethodStyle(NamedTuple):
    """Visual encoding and dodge offsets for an XAI explanation method."""

    color: str
    marker: str
    dodge_x: float
    dodge_y: float
    linestyle: str = "-"


WITHIN_ARCH_DATA: dict[str, dict[str, dict[str, tuple[float, float]]]] = {
    "CLIP ViT-B/16": {
        "Grad-CAM": {
            "corr": (0.92, 0.07),
            "iou5": (0.52, 0.15),
            "iou15": (0.62, 0.13),
            "iou25": (0.68, 0.12),
        },
        "MPM": {
            "corr": (0.97, 0.03),
            "iou5": (0.68, 0.14),
            "iou15": (0.75, 0.11),
            "iou25": (0.80, 0.09),
        },
        "LIME": {
            "corr": (0.96, 0.03),
            "iou5": (0.71, 0.25),
            "iou15": (0.76, 0.13),
            "iou25": (0.78, 0.10),
        },
    },
    "Barlow Twins": {
        "Grad-CAM": {
            "corr": (0.99, 0.01),
            "iou5": (0.79, 0.13),
            "iou15": (0.86, 0.08),
            "iou25": (0.90, 0.07),
        },
        "MPM": {
            "corr": (0.90, 0.07),
            "iou5": (0.48, 0.17),
            "iou15": (0.59, 0.13),
            "iou25": (0.65, 0.11),
        },
        "LIME": {
            "corr": (0.92, 0.06),
            "iou5": (0.59, 0.25),
            "iou15": (0.64, 0.14),
            "iou25": (0.68, 0.10),
        },
    },
    "DenseNet161": {
        "Grad-CAM": {
            "corr": (0.88, 0.12),
            "iou5": (0.52, 0.25),
            "iou15": (0.60, 0.19),
            "iou25": (0.66, 0.15),
        },
        "MPM": {
            "corr": (0.88, 0.08),
            "iou5": (0.45, 0.17),
            "iou15": (0.55, 0.13),
            "iou25": (0.61, 0.11),
        },
        "LIME": {
            "corr": (0.87, 0.08),
            "iou5": (0.49, 0.24),
            "iou15": (0.55, 0.13),
            "iou25": (0.61, 0.10),
        },
    },
    "VGG19": {
        "Grad-CAM": {
            "corr": (0.96, 0.03),
            "iou5": (0.67, 0.19),
            "iou15": (0.73, 0.13),
            "iou25": (0.77, 0.10),
        },
        "MPM": {
            "corr": (0.84, 0.10),
            "iou5": (0.41, 0.20),
            "iou15": (0.51, 0.15),
            "iou25": (0.58, 0.12),
        },
        "LIME": {
            "corr": (0.84, 0.09),
            "iou5": (0.46, 0.23),
            "iou15": (0.53, 0.14),
            "iou25": (0.58, 0.10),
        },
    },
    "VGG16": {
        "Grad-CAM": {
            "corr": (0.96, 0.03),
            "iou5": (0.66, 0.18),
            "iou15": (0.74, 0.13),
            "iou25": (0.78, 0.10),
        },
        "MPM": {
            "corr": (0.84, 0.10),
            "iou5": (0.40, 0.19),
            "iou15": (0.49, 0.14),
            "iou25": (0.56, 0.12),
        },
        "LIME": {
            "corr": (0.85, 0.10),
            "iou5": (0.44, 0.23),
            "iou15": (0.53, 0.13),
            "iou25": (0.59, 0.10),
        },
    },
    "EfficientNetB3": {
        "Grad-CAM": {
            "corr": (0.87, 0.13),
            "iou5": (0.47, 0.25),
            "iou15": (0.56, 0.20),
            "iou25": (0.62, 0.17),
        },
        "MPM": {
            "corr": (0.79, 0.12),
            "iou5": (0.37, 0.18),
            "iou15": (0.47, 0.14),
            "iou25": (0.53, 0.12),
        },
        "LIME": {
            "corr": (0.80, 0.11),
            "iou5": (0.42, 0.24),
            "iou15": (0.48, 0.14),
            "iou25": (0.54, 0.11),
        },
    },
    "ResNet152": {
        "Grad-CAM": {
            "corr": (0.99, 0.01),
            "iou5": (0.77, 0.14),
            "iou15": (0.86, 0.10),
            "iou25": (0.89, 0.08),
        },
        "MPM": {
            "corr": (0.88, 0.08),
            "iou5": (0.49, 0.17),
            "iou15": (0.57, 0.13),
            "iou25": (0.63, 0.11),
        },
        "LIME": {
            "corr": (0.89, 0.07),
            "iou5": (0.57, 0.25),
            "iou15": (0.59, 0.14),
            "iou25": (0.63, 0.10),
        },
    },
}

ARCHITECTURES_BY_PERFORMANCE: tuple[str, ...] = (
    "CLIP ViT-B/16",
    "Barlow Twins",
    "DenseNet161",
    "VGG19",
    "VGG16",
    "EfficientNetB3",
    "ResNet152",
)

ARCH_DISPLAY_NAMES: dict[str, str] = {
    "CLIP ViT-B/16": "CLIP",
    "Barlow Twins": "Barlow Twins",
    "DenseNet161": "DenseNet",
    "VGG19": "VGG-19",
    "VGG16": "VGG-16",
    "EfficientNetB3": "EfficientNet",
    "ResNet152": "ResNet",
}

METHODS: tuple[str, ...] = ("Grad-CAM", "MPM", "LIME")
IOU_KEYS: tuple[str, ...] = ("iou5", "iou15", "iou25")

METHOD_STYLES: dict[str, MethodStyle] = {
    "Grad-CAM": MethodStyle(color="#0072B2", marker="o", dodge_x=-0.075, dodge_y=-0.21),
    "MPM": MethodStyle(color="#D55E00", marker="s", dodge_x=0.00, dodge_y=0.00),
    "LIME": MethodStyle(color="#009E73", marker="^", dodge_x=0.075, dodge_y=0.21),
}

BW_METHOD_STYLES: dict[str, MethodStyle] = {
    "Grad-CAM": MethodStyle(
        color="#111111", marker="o", dodge_x=-0.075, dodge_y=-0.21, linestyle="-"
    ),
    "MPM": MethodStyle(
        color="#111111", marker="s", dodge_x=0.00, dodge_y=0.00, linestyle="--"
    ),
    "LIME": MethodStyle(
        color="#111111", marker="^", dodge_x=0.075, dodge_y=0.21, linestyle=":"
    ),
}

DEFAULT_TEST_IMAGE_COUNT: int = 273
DEFAULT_OUTPUT_DIR = Path("Outputs/Experiment_2_variants/Plots")
DEFAULT_FILE_STEM = "within_arch_consistency_profiles"

AXIS_COLOR = "#64748B"
GRID_COLOR = "#E2E8F0"
DIVIDER_COLOR = "#CBD5E1"
TEXT_DARK = "#0F172A"
TEXT_MID = "#334155"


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
    sem_divisor: float,
    show_y: bool,
    show_x: bool,
    styles: dict[str, MethodStyle] = METHOD_STYLES,
) -> None:
    """Render one architecture's 3-line IoU (5%, 15%, 25%) panel with ±1 SEM bars."""
    x_iou = np.array([0.0, 1.0, 2.0])
    arch_data = WITHIN_ARCH_DATA[architecture]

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
        ax.set_xticklabels(["5%", "15%", "25%"], fontsize=6.8, color=TEXT_MID)
        ax.tick_params(axis="x", length=2.2, width=0.7, color=AXIS_COLOR, pad=2.5)
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis="x", length=0)

    ax.set_ylim(0.32, 1.03)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    if show_y:
        ax.tick_params(axis="y", labelsize=7.7, colors=TEXT_MID, length=2.5, width=0.75)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)

    ax.grid(axis="y", linestyle=":", linewidth=0.55, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(AXIS_COLOR)
    ax.spines["bottom"].set_linewidth(0.8)
    if show_y:
        ax.spines["left"].set_color(AXIS_COLOR)
        ax.spines["left"].set_linewidth(0.8)
    else:
        ax.spines["left"].set_visible(False)

    ax.set_title(
        ARCH_DISPLAY_NAMES[architecture],
        loc="left",
        fontsize=7.8,
        fontweight="bold",
        color=TEXT_DARK,
        pad=9,
    )


def _plot_legend_card(
    ax: plt.Axes,
    styles: dict[str, MethodStyle] = METHOD_STYLES,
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
    legend.get_title().set_color(TEXT_DARK)
    legend.get_frame().set_linewidth(0.75)


def _plot_pearson_panel(
    ax: plt.Axes,
    architectures: Sequence[str],
    sem_divisor: float,
    styles: dict[str, MethodStyle] = METHOD_STYLES,
) -> None:
    """Render Panel B (Pearson Correlation horizontal dot-and-SEM strip)."""
    y_pos = np.arange(len(architectures))
    for row_idx in range(1, len(architectures), 2):
        ax.axhspan(row_idx - 0.5, row_idx + 0.5, color="#F4F6F9", zorder=0, lw=0)

    for method in METHODS:
        style = styles[method]
        means, sems = _extract_means_and_sems(
            [WITHIN_ARCH_DATA[arch][method]["corr"] for arch in architectures],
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

    ax.grid(axis="x", linestyle=":", linewidth=0.55, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(0.70, 1.018)
    ax.set_xticks([0.7, 0.8, 0.9, 1.0])
    ax.set_xticklabels(["0.7", "0.8", "0.9", "1.0"])
    ax.tick_params(
        axis="x",
        labelsize=7.7,
        colors=TEXT_MID,
        length=2.5,
        width=0.75,
        pad=3,
    )

    display_labels = [ARCH_DISPLAY_NAMES[arch] for arch in architectures]
    ax.set_ylim(len(architectures) - 0.5, -0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(display_labels, fontsize=7.7, color=TEXT_DARK, fontweight="bold")
    ax.tick_params(axis="y", length=0, pad=6)

    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(AXIS_COLOR)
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
        color=TEXT_DARK,
    )
    fig.text(
        b_labels_left_x,
        header_y,
        "B  Pearson Correlation",
        ha="left",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=TEXT_DARK,
    )
    fig.text(
        pos_tl.x0 - 0.050,
        0.5 * (pos_bl.y0 + pos_tl.y1),
        "Spatial IoU (mean ± 1 SEM)",
        va="center",
        ha="center",
        rotation="vertical",
        fontsize=8.4,
        color=TEXT_MID,
    )

    bottom_label_y = pos_bl.y0 - 0.082
    fig.text(
        0.5 * (pos_bl.x0 + pos_br_plot.x1),
        bottom_label_y,
        "Top-p% saliency threshold",
        ha="center",
        va="top",
        fontsize=8.4,
        color=TEXT_MID,
    )
    fig.text(
        0.5 * (pos_b.x0 + pos_b.x1),
        bottom_label_y,
        "Pearson Correlation (mean ± 1 SEM)",
        ha="center",
        va="top",
        fontsize=8.4,
        color=TEXT_MID,
    )

    fig.add_artist(
        mlines.Line2D(
            [sep_x, sep_x],
            [pos_bl.y0, header_y + 0.030],
            transform=fig.transFigure,
            color=DIVIDER_COLOR,
            linewidth=1.2,
        )
    )


def render_within_arch_profile_figure(
    output_dir: Path,
    file_stem: str = DEFAULT_FILE_STEM,
    architectures: Sequence[str] = ARCHITECTURES_BY_PERFORMANCE,
    n_samples: int = DEFAULT_TEST_IMAGE_COUNT,
    dpi: int = 600,
    bw: bool = False,
) -> tuple[Path, Path]:
    """Render Panel A (7 Spatial IoU sub-panels) + full-height Panel B (Pearson Correlation).

    Args:
        output_dir: Destination directory for the exported PDF and PNG files.
        file_stem: Base filename without extension.
        architectures: Row/panel display order of model architectures.
        n_samples: Sample size used to compute SEM = SD / sqrt(n_samples).
        dpi: Export resolution in dots per inch for PDF and PNG outputs.
        bw: If True, render using black-and-white/grayscale styles and distinct
            linestyles.

    Returns:
        Tuple of paths to the saved PDF and PNG files.
    """
    styles = BW_METHOD_STYLES if bw else METHOD_STYLES
    output_dir.mkdir(parents=True, exist_ok=True)
    sem_divisor = float(np.sqrt(n_samples))

    sns.set_theme(style="white")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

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
            sem_divisor=sem_divisor,
            show_y=is_first_col,
            show_x=is_first_col,
            styles=styles,
        )

    _plot_legend_card(axes_a[-1], styles=styles)

    ax_b = fig.add_subplot(outer[1])
    _plot_pearson_panel(
        ax_b, architectures=architectures, sem_divisor=sem_divisor, styles=styles
    )
    _add_figure_annotations(fig, axes_a=axes_a, ax_b=ax_b)

    pdf_path = output_dir / f"{file_stem}.pdf"
    png_path = output_dir / f"{file_stem}.png"
    fig.savefig(pdf_path, dpi=dpi, bbox_inches="tight", pad_inches=0.07)
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)

    logger.info("Saved consistency profile PDF to %s", pdf_path)
    logger.info("Saved consistency profile PNG to %s", png_path)
    return pdf_path, png_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for profile figure generation.

    Args:
        argv: Optional sequence of CLI argument strings.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Generate the 2-panel (Spatial IoU + Pearson Correlation) "
            "within-architecture consistency profile figure (mean ± 1 SEM across "
            "N = 273 test images)."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for exported PDF and PNG files.",
    )
    parser.add_argument(
        "--file-stem",
        type=str,
        default=DEFAULT_FILE_STEM,
        help="Base filename without extension.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=DEFAULT_TEST_IMAGE_COUNT,
        help="Sample size N for SEM = SD / sqrt(N) (default: 273).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="Export DPI for PDF and PNG outputs (default: 600).",
    )
    parser.add_argument(
        "--bw",
        action="store_true",
        help="Render in black-and-white / grayscale with distinct linestyles.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the CLI entrypoint to generate the profile consistency figure.

    Args:
        argv: Optional sequence of CLI argument strings.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    args = parse_args(argv)
    render_within_arch_profile_figure(
        output_dir=args.output_dir,
        file_stem=args.file_stem,
        n_samples=args.n_samples,
        dpi=args.dpi,
        bw=args.bw,
    )


if __name__ == "__main__":
    main()
