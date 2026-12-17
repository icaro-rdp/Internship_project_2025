"""Throwaway prototype benchmarking black-box LIME on 7-model ensembles.

Evaluates feasibility, local surrogate fidelity (R^2), mathematical equivalence
with analytic linear combinations of Experiment 2 superpixel betas, and GPU
wall-clock runtime against Multiscale Pixel Masking (MPM). Performs zero writes
to ``Outputs/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torchvision.transforms.functional as TF
from scipy.stats import pearsonr
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Image_Authenticity_prediction.main.data import IMAGENET_DATASET
from Image_Authenticity_prediction.main.Models import (
    BarlowTwinsAuthenticityPredictor,
    CLIPViTAuthenticityPredictor,
    DenseNet161AuthenticityPredictor,
    EfficientNetB3AuthenticityPredictor,
    ResNet152AuthenticityPredictor,
    VGG16AuthenticityPredictor,
    VGG19AuthenticityPredictor,
)
from Image_Authenticity_prediction.main.Utils.explainability import (
    LIME,
    MultiscalePixelMasking,
    compute_slic_segments,
)
from Image_Authenticity_prediction.main.Utils.visualization import (
    render_overlay_rgb,
)

logger = logging.getLogger(__name__)

CANONICAL_MODELS: tuple[str, ...] = (
    "vgg16",
    "vgg19",
    "resnet152",
    "densenet161",
    "efficientnetb3",
    "barlowtwins",
    "clip_vit_b16",
)

MODEL_CLASSES: dict[str, type[nn.Module]] = {
    "vgg16": VGG16AuthenticityPredictor,
    "vgg19": VGG19AuthenticityPredictor,
    "resnet152": ResNet152AuthenticityPredictor,
    "densenet161": DenseNet161AuthenticityPredictor,
    "efficientnetb3": EfficientNetB3AuthenticityPredictor,
    "barlowtwins": BarlowTwinsAuthenticityPredictor,
    "clip_vit_b16": CLIPViTAuthenticityPredictor,
}

TIER2_WEIGHTS_DIR = Path(
    "/mnt/storage/tier2/urihas/projects/HASURI002X49/icaro/Outputs/Experiment_1_variants/Weights"
)
STACKING_COEFFS_PATH = (
    PROJECT_ROOT / "Outputs/Experiment_3_ensemble/Weights/stacking_coefficients.json"
)
EXP2_LIME_DIR = PROJECT_ROOT / "Outputs/Experiment_2_variants/XAI_Maps/LIME"
EXP3_MPM_DIR = (
    PROJECT_ROOT / "Outputs/Experiment_3_ensemble/XAI_Maps/Multiscale_Pixel_Masking"
)

INET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
INET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
CLIP_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class LiveLimeResult:
    """Container for one live black-box Ensemble LIME measurement."""

    test_idx: int
    mode: str
    elapsed_sec: float
    peak_vram_mb: float
    r2: float
    beta: np.ndarray
    heatmap: np.ndarray


def resolve_weights_dir(variant: int) -> Path:
    """Resolve the directory holding Experiment 1A base checkpoints.

    Args:
        variant: Ensemble variant index (1..10).

    Returns:
        Directory path containing ``{model}_exp1a_variant{variant}_best.pth``.

    Raises:
        FileNotFoundError: If no candidate directory holds the expected checkpoint.
    """
    probe_name = f"vgg16_exp1a_variant{variant}_best.pth"
    candidates: list[Path] = []
    env_dir = os.environ.get("EXP1_WEIGHTS_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(PROJECT_ROOT / "Outputs/Experiment_1_variants/Weights")
    candidates.append(TIER2_WEIGHTS_DIR)

    for candidate in candidates:
        if (candidate / probe_name).is_file():
            return candidate

    raise FileNotFoundError(
        f"Could not find {probe_name} in any candidate weights directory: {candidates}"
    )


def load_stacking_coefficients(variant: int) -> tuple[np.ndarray, float]:
    """Load level-1 Ridge stacking weights and intercept for a variant.

    Args:
        variant: Ensemble variant index (1..10).

    Returns:
        Tuple containing the ``(7,)`` float64 weight vector ordered by
        ``CANONICAL_MODELS`` and the scalar intercept.

    Raises:
        KeyError: If the requested variant is missing from the metadata JSON.
    """
    with STACKING_COEFFS_PATH.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    for entry in payload["variants"]:
        if int(entry["variant_idx"]) == variant:
            weights_map = entry["weights_by_model"]
            weights = np.array(
                [float(weights_map[name]) for name in CANONICAL_MODELS],
                dtype=np.float64,
            )
            return weights, float(entry["intercept"])

    raise KeyError(f"Variant {variant} not found in {STACKING_COEFFS_PATH}")


class EnsembleBlackBoxPredictor(nn.Module):
    """Unified 7-architecture black-box wrapper outputting Bagging and Stacking scores.

    Accepts canonical ``(B, 3, 224, 224)`` ImageNet-normalized tensors and
    internally performs exact uint8 dequantization, ``300x300`` resizing for
    DenseNet-161, and CLIP normalization so ``LIME`` and ``MultiscalePixelMasking``
    can probe the entire ensemble end-to-end.
    """

    inet_mean: torch.Tensor
    inet_std: torch.Tensor
    clip_mean: torch.Tensor
    clip_std: torch.Tensor
    bag_weights: torch.Tensor
    stack_weights: torch.Tensor
    stack_intercept: torch.Tensor

    def __init__(
        self,
        weights_dir: Path,
        variant: int,
        stack_weights: np.ndarray,
        stack_intercept: float,
        device: torch.device,
    ) -> None:
        """Initialize all 7 frozen base models and ensemble combiner buffers.

        Args:
            weights_dir: Directory containing Experiment 1A ``.pth`` checkpoints.
            variant: Ensemble variant index (1..10).
            stack_weights: Array of 7 Ridge weights aligned to ``CANONICAL_MODELS``.
            stack_intercept: Scalar stacking intercept.
            device: Target compute device.
        """
        super().__init__()
        loaded_models: dict[str, nn.Module] = {}
        for model_name in CANONICAL_MODELS:
            ckpt_path = weights_dir / f"{model_name}_exp1a_variant{variant}_best.pth"
            model_cls = MODEL_CLASSES[model_name]
            model = model_cls(freeze_backbone=True)
            state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            model.to(device=device, dtype=torch.float32)
            model.eval()
            model.requires_grad_(False)
            loaded_models[model_name] = model

        self.models = nn.ModuleDict(loaded_models)

        self.register_buffer(
            "inet_mean",
            torch.tensor(INET_MEAN, dtype=torch.float32, device=device).view(
                1, 3, 1, 1
            ),
            persistent=False,
        )
        self.register_buffer(
            "inet_std",
            torch.tensor(INET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "clip_mean",
            torch.tensor(CLIP_MEAN, dtype=torch.float32, device=device).view(
                1, 3, 1, 1
            ),
            persistent=False,
        )
        self.register_buffer(
            "clip_std",
            torch.tensor(CLIP_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "bag_weights",
            torch.full(
                (1, len(CANONICAL_MODELS)),
                1.0 / len(CANONICAL_MODELS),
                dtype=torch.float32,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "stack_weights",
            torch.tensor(stack_weights, dtype=torch.float32, device=device).view(1, -1),
            persistent=False,
        )
        self.register_buffer(
            "stack_intercept",
            torch.tensor(stack_intercept, dtype=torch.float32, device=device),
            persistent=False,
        )

    def forward(self, x_inet: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Bagging and Stacking ensemble predictions for a perturbed batch.

        Args:
            x_inet: ImageNet-normalized tensor of shape ``(B, 3, 224, 224)``.

        Returns:
            Tuple ``(ensemble_preds, base_preds)`` where ``ensemble_preds`` has
            shape ``(B, 2)`` (column 0 = Bagging, column 1 = Stacking) and
            ``base_preds`` has shape ``(B, 7)``.
        """
        pert_u8 = (
            torch.clamp((x_inet * self.inet_std + self.inet_mean) * 255.0, 0.0, 255.0)
            .round()
            .to(torch.uint8)
        )
        resized_u8 = TF.resize(pert_u8, [300, 300], antialias=True)
        x_densenet = (
            (resized_u8.to(torch.float32) / 255.0) - self.inet_mean
        ) / self.inet_std
        x_clip = ((pert_u8.to(torch.float32) / 255.0) - self.clip_mean) / self.clip_std

        per_model_outputs: list[torch.Tensor] = []
        for model_name in CANONICAL_MODELS:
            if model_name == "densenet161":
                inp = x_densenet
            elif model_name == "clip_vit_b16":
                inp = x_clip
            else:
                inp = x_inet
            preds, _ = self.models[model_name](inp)
            per_model_outputs.append(preds.view(-1, 1))

        base_preds = torch.cat(per_model_outputs, dim=1)
        bag_pred = (base_preds * self.bag_weights).sum(dim=1, keepdim=True)
        stack_pred = (base_preds * self.stack_weights).sum(
            dim=1, keepdim=True
        ) + self.stack_intercept
        return torch.cat([bag_pred, stack_pred], dim=1), base_preds


def _sync_if_cuda(device: torch.device) -> None:
    """Synchronize CUDA stream when running on GPU."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def select_quantile_test_indices(num_images: int) -> tuple[list[int], np.ndarray]:
    """Select quantile-stratified indices from the 273-image global test split.

    Args:
        num_images: Number of quantile samples to select.

    Returns:
        Tuple of selected test indices ordered from lowest to highest MOS and
        the full 1D array of test Authenticity MOS values.
    """
    test_subset = IMAGENET_DATASET["test"]
    base_ds = test_subset.dataset
    global_indices = list(test_subset.indices)
    scores = np.array(
        [float(base_ds.data.iloc[int(idx), 1]) for idx in global_indices],
        dtype=np.float64,
    )
    sorted_order = np.argsort(scores)
    positions = np.linspace(0, len(sorted_order) - 1, num_images).round().astype(int)
    selected = [int(sorted_order[pos]) for pos in positions]
    return selected, scores


def tensor_to_rgb_float01(img_inet: torch.Tensor) -> np.ndarray:
    """Convert an ImageNet-normalized ``(3, H, W)`` tensor to float RGB in ``[0, 1]``."""
    mean = np.array(INET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(INET_STD, dtype=np.float32).reshape(3, 1, 1)
    rgb = np.clip(img_inet.detach().cpu().numpy() * std + mean, 0.0, 1.0)
    return np.transpose(rgb, (1, 2, 0)).astype(np.float32)


def safe_pearson(arr_a: np.ndarray, arr_b: np.ndarray) -> float:
    """Compute Pearson correlation, returning 0.0 if either vector is constant."""
    flat_a = np.asarray(arr_a, dtype=np.float64).ravel()
    flat_b = np.asarray(arr_b, dtype=np.float64).ravel()
    if np.std(flat_a) < 1e-12 or np.std(flat_b) < 1e-12:
        return 0.0
    corr, _ = pearsonr(flat_a, flat_b)
    return float(corr)


def format_duration(seconds: float) -> str:
    """Format a duration in seconds into a readable ms/s/min/h string."""
    if seconds < 1.0:
        return f"{seconds * 1000.0:.1f} ms"
    if seconds < 60.0:
        return f"{seconds:.2f} s"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.2f} min"
    return f"{seconds / 3600.0:.2f} h"


def benchmark_slic_overhead(sample_indices: list[int]) -> float:
    """Measure CPU SLIC superpixel computation time across sample images."""
    test_subset = IMAGENET_DATASET["test"]
    elapsed_list: list[float] = []
    for test_idx in sample_indices:
        img_tensor, _ = test_subset[test_idx]
        img_u8 = (tensor_to_rgb_float01(img_tensor) * 255.0).round().astype(np.uint8)
        t0 = time.perf_counter()
        _ = compute_slic_segments(img_u8, n_segments=150, compactness=10.0)
        elapsed_list.append(time.perf_counter() - t0)
    return float(np.mean(elapsed_list))


def run_live_lime_suite(
    ensemble: EnsembleBlackBoxPredictor,
    sample_indices: list[int],
    slic_segments: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> dict[str, list[LiveLimeResult]]:
    """Run live black-box LIME (M=1200) for Bagging and Stacking on sample images."""
    test_subset = IMAGENET_DATASET["test"]
    explainer = LIME(
        ensemble,
        n_segments=150,
        compactness=10.0,
        num_perturbations=1200,
        keep_prob=0.7,
        kernel_width=0.25,
        ridge_alpha=1.0,
        seed=0,
        batch_size=batch_size,
        norm_mean=INET_MEAN,
        norm_std=INET_STD,
    )

    results: dict[str, list[LiveLimeResult]] = {"bagging": [], "stacking": []}
    modes: tuple[tuple[str, int], ...] = (("bagging", 0), ("stacking", 1))

    for mode_name, target_idx in modes:
        for test_idx in sample_indices:
            img_tensor, _ = test_subset[test_idx]
            seg_i = slic_segments[test_idx]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            heatmap = explainer.generate_map(
                img_tensor, target_index=target_idx, segments=seg_i, normalize=True
            )
            _sync_if_cuda(device)
            elapsed = time.perf_counter() - t0
            peak_mb = (
                torch.cuda.max_memory_allocated(device) / (1024.0**2)
                if device.type == "cuda"
                else 0.0
            )
            assert explainer.last_beta is not None
            assert explainer.last_r2 is not None
            results[mode_name].append(
                LiveLimeResult(
                    test_idx=test_idx,
                    mode=mode_name,
                    elapsed_sec=elapsed,
                    peak_vram_mb=peak_mb,
                    r2=float(explainer.last_r2),
                    beta=explainer.last_beta.copy(),
                    heatmap=heatmap.copy(),
                )
            )
    return results


def run_perturbation_sweep(
    ensemble: EnsembleBlackBoxPredictor,
    sweep_indices: list[int],
    slic_segments: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> list[dict[str, float]]:
    """Sweep LIME perturbation budget M on Stacking across representative images."""
    test_subset = IMAGENET_DATASET["test"]
    budgets = (300, 600, 1200, 2400)
    maps_by_budget: dict[int, list[np.ndarray]] = {m: [] for m in budgets}
    times_by_budget: dict[int, list[float]] = {m: [] for m in budgets}
    r2_by_budget: dict[int, list[float]] = {m: [] for m in budgets}

    for num_pert in budgets:
        explainer = LIME(
            ensemble,
            n_segments=150,
            compactness=10.0,
            num_perturbations=num_pert,
            keep_prob=0.7,
            kernel_width=0.25,
            ridge_alpha=1.0,
            seed=0,
            batch_size=batch_size,
            norm_mean=INET_MEAN,
            norm_std=INET_STD,
        )
        for test_idx in sweep_indices:
            img_tensor, _ = test_subset[test_idx]
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            heatmap = explainer.generate_map(
                img_tensor,
                target_index=1,
                segments=slic_segments[test_idx],
                normalize=True,
            )
            _sync_if_cuda(device)
            times_by_budget[num_pert].append(time.perf_counter() - t0)
            maps_by_budget[num_pert].append(heatmap.copy())
            assert explainer.last_r2 is not None
            r2_by_budget[num_pert].append(float(explainer.last_r2))

    summary: list[dict[str, float]] = []
    ref_maps = maps_by_budget[2400]
    for num_pert in budgets:
        corrs = [
            safe_pearson(cur, ref)
            for cur, ref in zip(maps_by_budget[num_pert], ref_maps, strict=True)
        ]
        summary.append(
            {
                "num_perturbations": float(num_pert),
                "mean_sec": float(np.mean(times_by_budget[num_pert])),
                "mean_r2": float(np.mean(r2_by_budget[num_pert])),
                "corr_vs_2400": float(np.mean(corrs)),
            }
        )
    return summary


def compute_analytic_beta_reuse(
    variant: int,
    slic_segments: np.ndarray,
    stack_weights: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, list[np.ndarray]], float]:
    """Reconstruct full 273-image Bagging and Stacking LIME maps from Exp 2 betas.

    Args:
        variant: Ensemble variant index (1..10).
        slic_segments: Precomputed ``(273, 224, 224)`` SLIC superpixel array.
        stack_weights: ``(7,)`` Ridge weight vector ordered by ``CANONICAL_MODELS``.

    Returns:
        Tuple ``(maps_by_mode, betas_by_mode, elapsed_sec)``.
    """
    t0 = time.perf_counter()
    betas_archives = {
        name: np.load(EXP2_LIME_DIR / f"{name}_exp1a_variant{variant}_betas.npz")
        for name in CANONICAL_MODELS
    }

    n_test, height, width = slic_segments.shape
    bag_weights = np.full(
        len(CANONICAL_MODELS), 1.0 / len(CANONICAL_MODELS), dtype=np.float64
    )

    maps_by_mode: dict[str, np.ndarray] = {
        "bagging": np.empty((n_test, height, width), dtype=np.float32),
        "stacking": np.empty((n_test, height, width), dtype=np.float32),
    }
    betas_by_mode: dict[str, list[np.ndarray]] = {"bagging": [], "stacking": []}

    for idx in range(n_test):
        key = f"img_{idx:04d}"
        seg_i = slic_segments[idx]
        stacked_betas = np.stack(
            [betas_archives[name][key].astype(np.float64) for name in CANONICAL_MODELS],
            axis=0,
        )

        for mode_name, weights_vec in (
            ("bagging", bag_weights),
            ("stacking", stack_weights),
        ):
            beta_ens = (
                (weights_vec[:, None] * stacked_betas).sum(axis=0).astype(np.float32)
            )
            betas_by_mode[mode_name].append(beta_ens)
            heat = beta_ens[seg_i].astype(np.float32)
            max_abs = float(np.max(np.abs(heat))) + 1e-8
            maps_by_mode[mode_name][idx] = (heat / max_abs).astype(np.float32)

    elapsed = time.perf_counter() - t0
    return maps_by_mode, betas_by_mode, elapsed


def save_preview_figure(
    preview_path: Path,
    trio_indices: list[int],
    mos_scores: np.ndarray,
    live_stack_by_idx: dict[int, LiveLimeResult],
    analytic_stack_maps: np.ndarray,
    mpm_stack_maps: np.ndarray,
) -> None:
    """Save a 3x4 comparison figure (Stimulus, Live LIME, Analytic LIME, MPM)."""
    test_subset = IMAGENET_DATASET["test"]
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    tier_labels = ("Min Auth", "Median Auth", "Max Auth")

    fig, axes = plt.subplots(len(trio_indices), 4, figsize=(14, 10.5))
    col_titles = (
        "Original Stimulus",
        "Live Black-Box LIME (Stacking)",
        "Analytic Beta-Reuse LIME",
        "Ensemble MPM (Exp 3D)",
    )
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11, fontweight="bold", pad=8)

    for row, (tier, test_idx) in enumerate(zip(tier_labels, trio_indices, strict=True)):
        img_tensor, _ = test_subset[test_idx]
        img_rgb = tensor_to_rgb_float01(img_tensor)
        live_res = live_stack_by_idx[test_idx]
        analytic_map = analytic_stack_maps[test_idx]
        mpm_map = mpm_stack_maps[test_idx]
        corr_live_ana = safe_pearson(live_res.heatmap, analytic_map)

        panels = (
            (img_rgb * 255.0).round().astype(np.uint8),
            render_overlay_rgb(img_rgb, live_res.heatmap, cmap_name="bwr", alpha=0.55),
            render_overlay_rgb(img_rgb, analytic_map, cmap_name="bwr", alpha=0.55),
            render_overlay_rgb(img_rgb, mpm_map, cmap_name="bwr", alpha=0.55),
        )
        sub_labels = (
            f"{tier} (idx={test_idx}, MOS={mos_scores[test_idx]:.2f})",
            f"R^2={live_res.r2:.3f}, {live_res.elapsed_sec:.2f}s",
            f"r vs live = {corr_live_ana:.6f}",
            f"r vs LIME = {safe_pearson(mpm_map, live_res.heatmap):.3f}",
        )
        for col, (panel, xlabel) in enumerate(zip(panels, sub_labels, strict=True)):
            ax = axes[row, col]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(xlabel, fontsize=9)

    fig.tight_layout()
    fig.savefig(preview_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the ensemble LIME benchmark prototype."""
    parser = argparse.ArgumentParser(
        description="Benchmark feasibility and runtime of black-box LIME on 7-model ensembles."
    )
    parser.add_argument(
        "--variant",
        type=int,
        default=1,
        help="Variant index (1..10) to benchmark (default: 1).",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=5,
        help="Number of quantile-stratified test images for live LIME (default: 5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Perturbation batch size for GPU forward passes (default: 64).",
    )
    parser.add_argument(
        "--preview-path",
        type=Path,
        default=None,
        help="Optional output PNG path for visual side-by-side comparison.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the end-to-end Ensemble Black-Box LIME prototype benchmark."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    if args.num_images < 3:
        raise ValueError(f"--num-images must be >= 3, got {args.num_images}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        "Running prototype on device=%s (variant=%d, batch_size=%d)",
        device,
        args.variant,
        args.batch_size,
    )
    if device.type == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(device))

    weights_dir = resolve_weights_dir(args.variant)
    stack_weights, stack_intercept = load_stacking_coefficients(args.variant)
    logger.info("Resolved Exp 1A weights dir: %s", weights_dir)
    logger.info(
        "Stacking weights (%s): %s | intercept=%.4f",
        ", ".join(CANONICAL_MODELS),
        np.round(stack_weights, 4).tolist(),
        stack_intercept,
    )

    sample_indices, mos_scores = select_quantile_test_indices(args.num_images)
    trio_indices = [
        sample_indices[0],
        sample_indices[len(sample_indices) // 2],
        sample_indices[-1],
    ]
    logger.info(
        "Selected %d quantile test indices: %s (MOS: %s)",
        len(sample_indices),
        sample_indices,
        [round(float(mos_scores[i]), 2) for i in sample_indices],
    )

    slic_segments = np.load(EXP2_LIME_DIR / "slic_segments.npy")
    slic_cpu_sec = benchmark_slic_overhead(sample_indices)
    logger.info(
        "Loaded canonical SLIC segments %s | On-the-fly CPU SLIC: %.1f ms/image",
        slic_segments.shape,
        slic_cpu_sec * 1000.0,
    )

    _sync_if_cuda(device)
    t_load0 = time.perf_counter()
    ensemble = EnsembleBlackBoxPredictor(
        weights_dir=weights_dir,
        variant=args.variant,
        stack_weights=stack_weights,
        stack_intercept=stack_intercept,
        device=device,
    )
    _sync_if_cuda(device)
    load_sec = time.perf_counter() - t_load0
    base_vram_mb = (
        torch.cuda.memory_allocated(device) / (1024.0**2)
        if device.type == "cuda"
        else 0.0
    )
    logger.info(
        "Loaded 7-model ensemble in %.2f s | Model VRAM footprint: %.1f MiB",
        load_sec,
        base_vram_mb,
    )

    # Warm-up pass before timed runs
    test_subset = IMAGENET_DATASET["test"]
    warmup_img, _ = test_subset[sample_indices[0]]
    warmup_lime = LIME(
        ensemble,
        num_perturbations=128,
        batch_size=args.batch_size,
        norm_mean=INET_MEAN,
        norm_std=INET_STD,
    )
    _ = warmup_lime.generate_map(
        warmup_img, target_index=1, segments=slic_segments[sample_indices[0]]
    )
    _sync_if_cuda(device)

    # 1. Live Black-Box LIME (M=1200) on Bagging and Stacking
    live_results = run_live_lime_suite(
        ensemble=ensemble,
        sample_indices=sample_indices,
        slic_segments=slic_segments,
        device=device,
        batch_size=args.batch_size,
    )
    single_r2_by_model = {
        name: np.load(EXP2_LIME_DIR / f"{name}_exp1a_variant{args.variant}_r2.npy")
        for name in CANONICAL_MODELS
    }

    logger.info(
        "=== Live Black-Box Ensemble LIME (M=1200, batch_size=%d) ===", args.batch_size
    )
    for mode_name in ("bagging", "stacking"):
        runs = live_results[mode_name]
        mean_sec = float(np.mean([r.elapsed_sec for r in runs]))
        std_sec = float(np.std([r.elapsed_sec for r in runs]))
        mean_r2 = float(np.mean([r.r2 for r in runs]))
        max_vram = float(np.max([r.peak_vram_mb for r in runs]))
        logger.info(
            "  %-8s | latency=%.3f +/- %.3f s/img | mean R^2=%.4f | peak VRAM=%.1f MiB",
            mode_name,
            mean_sec,
            std_sec,
            mean_r2,
            max_vram,
        )

    logger.info(
        "=== Per-Image Surrogate Fidelity (R^2): Ensembles vs. 7 Single Models ==="
    )
    for idx_pos, test_idx in enumerate(sample_indices):
        bag_r2 = live_results["bagging"][idx_pos].r2
        stack_r2 = live_results["stacking"][idx_pos].r2
        single_vals = [float(single_r2_by_model[m][test_idx]) for m in CANONICAL_MODELS]
        clip_r2 = float(single_r2_by_model["clip_vit_b16"][test_idx])
        logger.info(
            "  idx=%3d (MOS=%5.2f) | Bag R^2=%.4f | Stack R^2=%.4f | 7-model mean=%.4f [%.4f, %.4f] | CLIP=%.4f",
            test_idx,
            mos_scores[test_idx],
            bag_r2,
            stack_r2,
            float(np.mean(single_vals)),
            float(np.min(single_vals)),
            float(np.max(single_vals)),
            clip_r2,
        )

    # 2. Perturbation budget sweep (M in {300, 600, 1200, 2400})
    sweep_summary = run_perturbation_sweep(
        ensemble=ensemble,
        sweep_indices=trio_indices,
        slic_segments=slic_segments,
        device=device,
        batch_size=args.batch_size,
    )
    logger.info("=== Perturbation Budget Sweep (Stacking, 3 quantile images) ===")
    for row in sweep_summary:
        logger.info(
            "  M=%4d | latency=%.3f s/img | mean R^2=%.4f | Pearson r vs M=2400=%.4f",
            int(row["num_perturbations"]),
            row["mean_sec"],
            row["mean_r2"],
            row["corr_vs_2400"],
        )

    # 3. Analytic Beta-Reuse across all 273 images + equivalence & MPM comparison
    analytic_maps, analytic_betas, analytic_total_sec = compute_analytic_beta_reuse(
        variant=args.variant,
        slic_segments=slic_segments,
        stack_weights=stack_weights,
    )
    logger.info(
        "=== Analytic Beta-Reuse (all 273 images, Bagging + Stacking) completed in %.3f s ===",
        analytic_total_sec,
    )

    for mode_name in ("bagging", "stacking"):
        map_corrs: list[float] = []
        map_max_diffs: list[float] = []
        beta_max_diffs: list[float] = []
        for res in live_results[mode_name]:
            ana_map = analytic_maps[mode_name][res.test_idx]
            ana_beta = analytic_betas[mode_name][res.test_idx]
            map_corrs.append(safe_pearson(res.heatmap, ana_map))
            map_max_diffs.append(float(np.max(np.abs(res.heatmap - ana_map))))
            beta_max_diffs.append(float(np.max(np.abs(res.beta - ana_beta))))

        mpm_maps = np.load(
            EXP3_MPM_DIR / f"{mode_name}_exp3_variant{args.variant}_maps.npy"
        )
        lime_vs_mpm = [
            safe_pearson(analytic_maps[mode_name][i], mpm_maps[i])
            for i in range(slic_segments.shape[0])
        ]
        logger.info(
            "  %-8s live vs analytic: mean r=%.8f, max |map_diff|=%.6f, max |beta_diff|=%.6f | 273-img LIME vs MPM r=%.4f +/- %.4f",
            mode_name,
            float(np.mean(map_corrs)),
            float(np.max(map_max_diffs)),
            float(np.max(beta_max_diffs)),
            float(np.mean(lime_vs_mpm)),
            float(np.std(lime_vs_mpm)),
        )

    # 4. Head-to-head live strided MPM timing on median image
    median_idx = trio_indices[1]
    median_img, _ = test_subset[median_idx]
    mpm_explainer = MultiscalePixelMasking(
        ensemble,
        sigma_list=[3, 17, 65],
        pixel_batch_size=args.batch_size,
        mask_value=0.0,
        stride=[2, 4, 16],
    )
    _sync_if_cuda(device)
    t_mpm0 = time.perf_counter()
    _ = mpm_explainer.generate_map(median_img, target_index=1, normalize=True)
    _sync_if_cuda(device)
    mpm_strided_sec = time.perf_counter() - t_mpm0
    mpm_stride1_sec = mpm_strided_sec * (150528.0 / 15876.0)

    lime_600_sec = next(
        row["mean_sec"] for row in sweep_summary if int(row["num_perturbations"]) == 600
    )
    lime_1200_sec = float(np.mean([r.elapsed_sec for r in live_results["stacking"]]))
    analytic_per_img_sec = analytic_total_sec / float(slic_segments.shape[0] * 2)

    logger.info("=== Runtime Extrapolation Table (measured on %s) ===", device)
    methods_table: tuple[tuple[str, float], ...] = (
        ("Analytic Beta-Reuse LIME (maps only, no R^2_ens)", analytic_per_img_sec),
        ("Live Black-Box LIME (M=600)", lime_600_sec),
        ("Live Black-Box LIME (M=1,200)", lime_1200_sec),
        ("Live Strided MPM (stride=[2,4,16], 15,876 passes)", mpm_strided_sec),
        (
            "Live Unstrided MPM (stride=[1,1,1], 150,528 passes, scaled)",
            mpm_stride1_sec,
        ),
    )
    for label, sec_per_img in methods_table:
        logger.info(
            "  %-60s | 1 img: %9s | 1 var (273): %9s | 10 vars (2730): %9s",
            label,
            format_duration(sec_per_img),
            format_duration(sec_per_img * 273.0),
            format_duration(sec_per_img * 2730.0),
        )

    if args.preview_path is not None:
        live_stack_by_idx = {res.test_idx: res for res in live_results["stacking"]}
        mpm_stack_maps = np.load(
            EXP3_MPM_DIR / f"stacking_exp3_variant{args.variant}_maps.npy"
        )
        save_preview_figure(
            preview_path=args.preview_path,
            trio_indices=trio_indices,
            mos_scores=mos_scores,
            live_stack_by_idx=live_stack_by_idx,
            analytic_stack_maps=analytic_maps["stacking"],
            mpm_stack_maps=mpm_stack_maps,
        )
        logger.info("Saved visual comparison preview to %s", args.preview_path)


if __name__ == "__main__":
    main()
