"""Shared styling, palettes, Parquet loaders, and export helpers for paper figures."""

from __future__ import annotations

import logging
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
PAPER_OUTPUT_ROOT = REPO_ROOT / "Outputs" / "paper"
PAPER_DATA_DIR = PAPER_OUTPUT_ROOT / "data"
PAPER_FIGURES_DIR = PAPER_OUTPUT_ROOT / "figures"
PAPER_TABLES_DIR = PAPER_OUTPUT_ROOT / "tables"

ARCH_ORDER_BY_PERFORMANCE: tuple[str, ...] = (
    "clip_vit_b16",
    "barlowtwins",
    "densenet161",
    "vgg19",
    "vgg16",
    "efficientnetb3",
    "resnet152",
)

ARCH_ORDER_BETWEEN: tuple[str, ...] = (
    "barlowtwins",
    "resnet152",
    "densenet161",
    "efficientnetb3",
    "vgg16",
    "vgg19",
    "clip_vit_b16",
)

ARCH_DISPLAY_NAMES: dict[str, str] = {
    "clip_vit_b16": "CLIP ViT-B/16",
    "barlowtwins": "Barlow Twins",
    "densenet161": "DenseNet161",
    "vgg19": "VGG19",
    "vgg16": "VGG16",
    "efficientnetb3": "EfficientNetB3",
    "resnet152": "ResNet152",
    "bagging": "Bagging Ensemble",
    "stacking": "Stacking Ensemble",
}

ARCH_SHORT_NAMES: dict[str, str] = {
    "clip_vit_b16": "CLIP",
    "barlowtwins": "Barlow Twins",
    "densenet161": "DenseNet",
    "vgg19": "VGG-19",
    "vgg16": "VGG-16",
    "efficientnetb3": "EfficientNet",
    "resnet152": "ResNet",
    "bagging": "Bagging",
    "stacking": "Stacking",
}

ARCH_MATRIX_NAMES: dict[str, str] = {
    "barlowtwins": "BarlowTwins",
    "resnet152": "ResNet152",
    "densenet161": "DenseNet161",
    "efficientnetb3": "EfficientNetB3",
    "vgg16": "VGG16",
    "vgg19": "VGG19",
    "clip_vit_b16": "CLIPViT",
}

SLATE_AXIS = "#64748B"
SLATE_GRID = "#E2E8F0"
SLATE_DIVIDER = "#CBD5E1"
SLATE_TEXT_DARK = "#0F172A"
SLATE_TEXT_MID = "#334155"


@dataclass(frozen=True)
class MethodVisualStyle:
    """Visual encoding and horizontal/vertical dodge offsets for an XAI method."""

    color: str
    marker: str
    dodge_x: float
    dodge_y: float
    linestyle: str = "-"


METHOD_STYLES_COLOR: dict[str, MethodVisualStyle] = {
    "Grad-CAM": MethodVisualStyle(
        color="#0072B2", marker="o", dodge_x=-0.075, dodge_y=-0.21, linestyle="-"
    ),
    "MPM": MethodVisualStyle(
        color="#D55E00", marker="s", dodge_x=0.00, dodge_y=0.00, linestyle="-"
    ),
    "LIME": MethodVisualStyle(
        color="#009E73", marker="^", dodge_x=0.075, dodge_y=0.21, linestyle="-"
    ),
}

METHOD_STYLES_BW: dict[str, MethodVisualStyle] = {
    "Grad-CAM": MethodVisualStyle(
        color="#111111", marker="o", dodge_x=-0.075, dodge_y=-0.21, linestyle="-"
    ),
    "MPM": MethodVisualStyle(
        color="#111111", marker="s", dodge_x=0.00, dodge_y=0.00, linestyle="--"
    ),
    "LIME": MethodVisualStyle(
        color="#111111", marker="^", dodge_x=0.075, dodge_y=0.21, linestyle=":"
    ),
}


def get_paper_rcparams(
    *,
    font_size: float = 9.0,
    serif: bool = False,
    hide_top_right_spines: bool = True,
) -> dict[str, object]:
    """Build consistent matplotlib rcParams for publication figures.

    Args:
        font_size: Base font size in points.
        serif: Use serif font stack (for booktabs-style figures) instead of sans-serif.
        hide_top_right_spines: Whether to disable top and right axis spines globally.

    Returns:
        Dictionary suitable for ``plt.rcParams.update`` or ``mpl.rc_context``.
    """
    params: dict[str, object] = {
        "font.size": font_size,
        "axes.linewidth": 0.75,
        "axes.spines.top": not hide_top_right_spines,
        "axes.spines.right": not hide_top_right_spines,
        "xtick.major.size": 3.0,
        "ytick.major.size": 2.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
    if serif:
        params["font.family"] = "serif"
        params["font.serif"] = ["STIX Two Text", "STIXGeneral", "DejaVu Serif"]
    else:
        params["font.family"] = "sans-serif"
        params["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    return params


@contextmanager
def paper_style_context(
    *,
    font_size: float = 9.0,
    serif: bool = False,
    hide_top_right_spines: bool = True,
) -> Generator[None]:
    """Context manager applying canonical paper matplotlib styling."""
    params = get_paper_rcparams(
        font_size=font_size,
        serif=serif,
        hide_top_right_spines=hide_top_right_spines,
    )
    with mpl.rc_context(rc=params):
        yield


def style_clean_axis(
    ax: Axes,
    *,
    tick_labelsize: float = 8.0,
    grid_axis: str | None = None,
) -> None:
    """Apply clean spine, tick, and optional grid formatting to an axis."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=tick_labelsize)
    if grid_axis is not None:
        ax.grid(
            axis=grid_axis, linestyle="--", linewidth=0.5, color=SLATE_GRID, alpha=0.8
        )
    else:
        ax.grid(False)


def add_panel_label(
    ax: Axes,
    label: str,
    *,
    x: float = -0.15,
    y: float = 1.05,
    fontsize: float = 11.0,
    color: str = "black",
    va: str = "top",
    ha: str = "left",
) -> None:
    """Draw a bold panel identifier (e.g. ``A``, ``B``, ``C``) in axes coordinates."""
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        va=va,
        ha=ha,
    )


def save_paper_figure(
    fig: Figure,
    output_base: Path,
    *,
    formats: Sequence[str] = ("pdf",),
    dpi: int = 600,
    pad_inches: float = 0.06,
    close: bool = True,
) -> list[Path]:
    """Save a figure in one or more formats with consistent publication settings.

    Args:
        fig: Matplotlib Figure to save.
        output_base: Target file path (suffix is replaced per format).
        formats: Iterable of output formats (e.g. ``("pdf",)`` or ``("pdf", "png")``).
        dpi: Resolution for raster outputs and embedded raster artists.
        pad_inches: Padding around the tight bounding box.
        close: Whether to close the figure after saving.

    Returns:
        List of written file paths.
    """
    output_base.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        out_path = output_base.with_suffix(f".{fmt.lstrip('.')}")
        save_kwargs: dict[str, object] = {
            "format": fmt,
            "facecolor": "white",
            "bbox_inches": "tight",
            "pad_inches": pad_inches,
            "dpi": dpi,
        }
        fig.savefig(out_path, **save_kwargs)
        logger.info("Wrote figure %s", out_path)
        written.append(out_path)
    if close:
        plt.close(fig)
    return written


def load_paper_parquet(name: str, data_dir: Path = PAPER_DATA_DIR) -> pd.DataFrame:
    """Load a Parquet dataset from the paper results store.

    Args:
        name: Dataset stem (with or without ``.parquet`` suffix).
        data_dir: Directory containing paper Parquet files.

    Returns:
        Loaded pandas DataFrame.

    Raises:
        FileNotFoundError: If the requested Parquet file is missing.
    """
    filename = name if name.endswith(".parquet") else f"{name}.parquet"
    path = data_dir / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Paper Parquet dataset not found: {path}. "
            "Run scripts/python/data/build_paper_parquet.py to generate it."
        )
    return pd.read_parquet(path)
