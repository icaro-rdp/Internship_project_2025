"""Generate Appendix Figure A.3: LIME superpixel tessellation and attribution map.

Reads a stimulus image from AIGCIQA2023 alongside its precomputed SLIC
segmentation (``slic_segments.npy``) and LIME attribution heatmap (`.npy`)
on compute hosts holding the dataset and Experiment 2 XAI maps.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors

from Image_Authenticity_prediction.main.Utils.paper_style import (
    PAPER_FIGURES_DIR,
    paper_style_context,
    save_paper_figure,
)
from Image_Authenticity_prediction.main.Utils.visualization import (
    render_overlay_rgb,
    render_slic_boundaries_rgb,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MAPS_DIR = REPO_ROOT / "Outputs" / "Experiment_2_variants" / "XAI_Maps"
DEFAULT_DATASET_DIR = (
    REPO_ROOT / "Image_Authenticity_prediction" / "Dataset" / "AIGCIQA2023"
)


def _center_crop_224(img_rgb: np.ndarray) -> np.ndarray:
    """Resize to 256x256 and center-crop to 224x224 matching model preprocessing."""
    resized = cv2.resize(img_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
    start = (256 - 224) // 2
    return resized[start : start + 224, start : start + 224]


def render_lime_method_figure(
    img_rgb: np.ndarray,
    slic_segments: np.ndarray,
    lime_map: np.ndarray,
    output_base: Path,
    *,
    cmap_name: str = "seismic",
    alpha: float = 0.48,
    formats: Sequence[str] = ("pdf",),
    dpi: int = 600,
) -> list[Path]:
    """Render side-by-side SLIC superpixel input and LIME attribution panels."""
    img_224 = _center_crop_224(img_rgb)
    slic_panel = render_slic_boundaries_rgb(
        img_224, slic_segments, color=(1.0, 1.0, 1.0)
    )
    max_abs = float(np.max(np.abs(lime_map)))
    norm_map = lime_map / max_abs if max_abs > 1e-8 else lime_map
    lime_panel = render_overlay_rgb(
        img_224.astype(np.float32) / 255.0,
        norm_map,
        cmap_name=cmap_name,
        alpha=alpha,
        symmetric=True,
    )

    with paper_style_context(font_size=9.0, hide_top_right_spines=False):
        fig = plt.figure(figsize=(8.6, 3.8))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.045], wspace=0.08)

        ax_left = fig.add_subplot(gs[0, 0])
        ax_left.imshow(slic_panel)
        ax_left.set_title(
            "Input image and superpixel features (SLIC)",
            fontsize=8.5,
            fontweight="bold",
            pad=6,
        )
        ax_left.axis("off")

        ax_right = fig.add_subplot(gs[0, 1])
        ax_right.imshow(lime_panel)
        ax_right.set_title(
            "LIME explanation: superpixel contributions to predicted authenticity",
            fontsize=8.5,
            fontweight="bold",
            pad=6,
        )
        ax_right.axis("off")

        cbar_ax = fig.add_subplot(gs[0, 2])
        sm = cm.ScalarMappable(
            norm=colors.Normalize(vmin=-1.0, vmax=1.0),
            cmap=plt.get_cmap(cmap_name),
        )
        cbar = fig.colorbar(sm, cax=cbar_ax)
        cbar.set_label("Normalized contribution", fontsize=8.5, labelpad=6)
        cbar.ax.tick_params(labelsize=7.5)
        cbar.ax.text(
            1.35,
            0.97,
            "↑ more authentic",
            transform=cbar.ax.transAxes,
            fontsize=7.5,
            va="top",
            ha="left",
        )
        cbar.ax.text(
            1.35,
            0.03,
            "↓ less authentic",
            transform=cbar.ax.transAxes,
            fontsize=7.5,
            va="bottom",
            ha="left",
        )

        return save_paper_figure(fig, output_base, formats=formats, dpi=dpi)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps-dir", type=Path, default=DEFAULT_MAPS_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--image-name", type=str, default="877.png")
    parser.add_argument("--model", type=str, default="clip_vit_b16")
    parser.add_argument("--output-dir", type=Path, default=PAPER_FIGURES_DIR)
    parser.add_argument("--file-stem", type=str, default="figLimeMethod")
    parser.add_argument("--formats", nargs="+", default=["pdf"])
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args(argv)

    manifest = json.loads(
        (args.maps_dir / "test_samples_manifest.json").read_text(encoding="utf-8")
    )
    matches = [m for m in manifest if m["image_name"] == args.image_name]
    if not matches:
        raise ValueError(
            f"Image {args.image_name} not found in test_samples_manifest.json"
        )
    test_idx = int(matches[0]["test_idx"])

    img_path = args.dataset_dir / "Image" / "allimg" / args.image_name
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read stimulus image: {img_path}")
    img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    lime_dir = args.maps_dir / "LIME"
    slic_segments = np.load(lime_dir / "slic_segments.npy")[test_idx]
    variant_maps = [
        np.load(lime_dir / f"{args.model}_exp1a_variant{k}_maps.npy")[test_idx]
        for k in range(1, 11)
    ]
    proto_map = np.mean(np.stack(variant_maps, axis=0), axis=0)

    render_lime_method_figure(
        img_rgb=img_rgb,
        slic_segments=slic_segments,
        lime_map=proto_map,
        output_base=args.output_dir / args.file_stem,
        formats=args.formats,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
