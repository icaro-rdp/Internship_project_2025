"""Build tidy Parquet datasets for all quantitative paper figures and tables.

Runs in two modes:

1. ``extract``: Reads raw compute-host outputs (Experiment 1/2/3 JSONs,
   `.npy` attribution maps, partial-correlation predictions, AIGCIQA2023 CSVs,
   and participant ``Single_scores``) and writes Parquet files (or intermediate
   CSV staging files when ``--staging-dir`` is given on hosts without
   ``pyarrow``).
2. ``from-staging``: Converts intermediate CSV staging files into compressed
   Parquet files under ``docs/paper/data/``.
"""

from __future__ import annotations

import argparse
import json
import logging
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from skimage.metrics import structural_similarity as ssim
from sklearn.mixture import GaussianMixture

from Image_Authenticity_prediction.main.Experiments.analysis_noise_ceiling import (
    METRIC_COLUMNS,
    build_metric_matrix,
    compute_split_half_by_subjects,
    load_and_aggregate_scores,
    load_removed_ids,
)
from Image_Authenticity_prediction.main.Utils.comparisons import (
    top_percent_iou,
    uniform_heatmaps,
)
from Image_Authenticity_prediction.main.Utils.paper_style import PAPER_DATA_DIR

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = PAPER_DATA_DIR
DEFAULT_DATASET_DIR = (
    REPO_ROOT / "Image_Authenticity_prediction" / "Dataset" / "AIGCIQA2023"
)
DEFAULT_SCORES_DIR = (
    REPO_ROOT / "Image_Authenticity_prediction" / "Dataset" / "Single_scores"
)

CANONICAL_MODELS: tuple[str, ...] = (
    "clip_vit_b16",
    "barlowtwins",
    "densenet161",
    "vgg19",
    "vgg16",
    "efficientnetb3",
    "resnet152",
)

BETWEEN_ARCH_ORDER: tuple[str, ...] = (
    "barlowtwins",
    "resnet152",
    "densenet161",
    "efficientnetb3",
    "vgg16",
    "vgg19",
    "clip_vit_b16",
)

DISPLAY_NAMES: dict[str, str] = {
    "clip_vit_b16": "CLIP ViT-B/16",
    "barlowtwins": "Barlow Twins",
    "densenet161": "DenseNet161",
    "vgg19": "VGG19",
    "vgg16": "VGG16",
    "efficientnetb3": "EfficientNetB3",
    "resnet152": "ResNet152",
    "bagging": "Bagging Ensemble",
    "stacking": "Stacking Ensemble",
    "intercept": "Intercept",
}

SHORT_NAMES: dict[str, str] = {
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

MATRIX_NAMES: dict[str, str] = {
    "barlowtwins": "BarlowTwins",
    "resnet152": "ResNet152",
    "densenet161": "DenseNet161",
    "efficientnetb3": "EfficientNetB3",
    "vgg16": "VGG16",
    "vgg19": "VGG19",
    "clip_vit_b16": "CLIPViT",
}

METHOD_DIRS: dict[str, str] = {
    "gradcam": "GradCAM",
    "mpm": "Multiscale_Pixel_Masking",
    "lime": "LIME",
}

METHOD_LABELS: dict[str, str] = {
    "gradcam": "Grad-CAM",
    "mpm": "MPM",
    "lime": "LIME",
}

MODEL_METADATA_ROWS: list[dict[str, Any]] = [
    {
        "architecture": "clip_vit_b16",
        "display_name": "CLIP ViT-B/16",
        "short_name": "CLIP",
        "paradigm": "Multimodal Vision Transformer",
        "input_resolution": "224x224",
        "gradcam_target_layer": "vision_model.encoder.layers.11.layer_norm1",
        "regression_head_arch": "512 -> 128 -> 1",
        "reg_head_params": 65793,
    },
    {
        "architecture": "vgg16",
        "display_name": "VGG16",
        "short_name": "VGG-16",
        "paradigm": "Supervised CNN",
        "input_resolution": "224x224",
        "gradcam_target_layer": "features.30",
        "regression_head_arch": "4096 -> 128 -> 1",
        "reg_head_params": 524545,
    },
    {
        "architecture": "vgg19",
        "display_name": "VGG19",
        "short_name": "VGG-19",
        "paradigm": "Supervised CNN",
        "input_resolution": "224x224",
        "gradcam_target_layer": "features.36",
        "regression_head_arch": "4096 -> 128 -> 1",
        "reg_head_params": 524545,
    },
    {
        "architecture": "efficientnetb3",
        "display_name": "EfficientNetB3",
        "short_name": "EfficientNet",
        "paradigm": "Supervised CNN",
        "input_resolution": "224x224",
        "gradcam_target_layer": "features.8.0",
        "regression_head_arch": "1536 -> 512 -> 128 -> 1",
        "reg_head_params": 852737,
    },
    {
        "architecture": "resnet152",
        "display_name": "ResNet152",
        "short_name": "ResNet",
        "paradigm": "Supervised CNN",
        "input_resolution": "224x224",
        "gradcam_target_layer": "features.7.2.conv3",
        "regression_head_arch": "2048 -> 512 -> 128 -> 1",
        "reg_head_params": 1114881,
    },
    {
        "architecture": "barlowtwins",
        "display_name": "Barlow Twins",
        "short_name": "Barlow Twins",
        "paradigm": "Self-Supervised Objective (ResNet-50)",
        "input_resolution": "224x224",
        "gradcam_target_layer": "features.7.2.conv3",
        "regression_head_arch": "2048 -> 512 -> 128 -> 1",
        "reg_head_params": 1114881,
    },
    {
        "architecture": "densenet161",
        "display_name": "DenseNet161",
        "short_name": "DenseNet",
        "paradigm": "Supervised CNN",
        "input_resolution": "300x300",
        "gradcam_target_layer": "features.denseblock4.denselayer24.conv2",
        "regression_head_arch": "2208 -> 512 -> 128 -> 1",
        "reg_head_params": 1196801,
    },
]


def _load_participant_long_df(scores_dir: Path, removed_ids: set[int]) -> pd.DataFrame:
    """Load all individual participant rating CSVs and compute per-rater z-scores."""
    frames: list[pd.DataFrame] = []
    for csv_path in sorted(scores_dir.glob("*_scores.csv")):
        raw = pd.read_csv(csv_path, header=None)
        if pd.isna(pd.to_numeric(raw.iloc[0, 1], errors="coerce")):
            raw = raw.iloc[1:].reset_index(drop=True)
        sub = pd.DataFrame(
            {
                "participant": csv_path.stem,
                "image_id": pd.to_numeric(raw.iloc[:, 1], errors="coerce"),
                "quality_raw": pd.to_numeric(raw.iloc[:, 4], errors="coerce"),
                "authenticity_raw": pd.to_numeric(raw.iloc[:, 5], errors="coerce"),
                "correspondence_raw": pd.to_numeric(raw.iloc[:, 6], errors="coerce"),
            }
        ).dropna(subset=["image_id"])
        sub["image_id"] = sub["image_id"].astype(int)
        for col in ("quality_raw", "authenticity_raw", "correspondence_raw"):
            std = float(sub[col].std(ddof=0))
            mean = float(sub[col].mean())
            sub[f"{col}_z"] = (sub[col] - mean) / std if std > 0 else 0.0
        frames.append(sub)

    long_df = pd.concat(frames, ignore_index=True)
    long_df["kept"] = ~long_df["image_id"].isin(removed_ids)
    return long_df


def build_dataset_ratings_and_psychometrics(
    dataset_dir: Path, scores_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-image aggregated ratings (2,400 rows) and psychometric summary."""
    kept_csv = pd.read_csv(dataset_dir / "real_images_annotations.csv")
    kept_csv["cohort"] = "kept"
    removed_csv = pd.read_csv(dataset_dir / "removed_images_details.csv")
    removed_csv["cohort"] = "removed"
    meta_df = pd.concat([kept_csv, removed_csv], ignore_index=True)
    meta_df["image_name"] = meta_df["image_path"].map(lambda p: Path(str(p)).name)
    meta_df["image_id"] = meta_df["image_name"].map(lambda n: int(Path(n).stem))
    meta_df = meta_df.rename(
        columns={
            "Quality": "quality_mos",
            "Authenticity": "authenticity_mos",
            "Correspondence": "correspondence_mos",
            "Challenge": "challenge",
            "Category": "category",
            "Prompt": "prompt",
        }
    )

    removed_ids = load_removed_ids(dataset_dir / "removed_images.txt")
    long_df = _load_participant_long_df(scores_dir, removed_ids)

    per_img_stats = (
        long_df.groupby("image_id")
        .agg(
            quality_mean_raw=("quality_raw", "mean"),
            authenticity_mean_raw=("authenticity_raw", "mean"),
            correspondence_mean_raw=("correspondence_raw", "mean"),
            authenticity_sd_z=("authenticity_raw_z", "std"),
            n_raters=("participant", "nunique"),
        )
        .reset_index()
    )

    per_image_df = (
        meta_df[
            [
                "image_id",
                "image_name",
                "cohort",
                "model",
                "challenge",
                "category",
                "prompt",
                "quality_mos",
                "authenticity_mos",
                "correspondence_mos",
            ]
        ]
        .merge(per_img_stats, on="image_id", how="left")
        .sort_values("image_id")
        .reset_index(drop=True)
    )

    # Psychometrics (split-half reliability + paired t-tests + GMM bimodality)
    psych_rows: list[dict[str, Any]] = []
    candidate_files = sorted(scores_dir.glob("*_scores.csv"))
    bin_edges = np.linspace(0.0, 5.0, 21)
    load_and_aggregate_scores(candidate_files, removed_ids, bin_edges)

    for metric_name, col_idx in METRIC_COLUMNS.items():
        matrix = build_metric_matrix(candidate_files, col_idx, removed_ids)
        _, summary = compute_split_half_by_subjects(
            matrix,
            use_strict_complete_case=False,
            subj_cov_thresh=0.90,
            img_cov_thresh=0.90,
            min_half_fraction=0.70,
            n_splits=20,
            seed=12345,
        )
        psych_rows.append(
            {
                "analysis": "split_half_reliability",
                "metric": metric_name.lower(),
                "value": float(summary["mean_r_split"]),
                "secondary_value": float(summary["mean_r_sb_full"]),
                "tertiary_value": float(summary["noise_ceiling_r_max"]),
                "notes": "value=raw_split_r; secondary=spearman_brown_r; tertiary=noise_ceiling_r",
            }
        )

    subj_means = (
        long_df.groupby(["participant", "kept"])[
            ["authenticity_raw", "quality_raw", "correspondence_raw"]
        ]
        .mean()
        .unstack("kept")
    )
    for raw_col, label in (
        ("authenticity_raw", "authenticity"),
        ("quality_raw", "quality"),
        ("correspondence_raw", "correspondence"),
    ):
        kept_vals = subj_means[(raw_col, True)]
        removed_vals = subj_means[(raw_col, False)]
        diff = kept_vals - removed_vals
        t_res = stats.ttest_rel(kept_vals, removed_vals)
        cohen_d = float(diff.mean() / diff.std(ddof=1))
        psych_rows.append(
            {
                "analysis": "kept_vs_removed_ttest",
                "metric": label,
                "value": float(removed_vals.mean()),
                "secondary_value": float(kept_vals.mean()),
                "tertiary_value": float(t_res.statistic),
                "notes": f"p={t_res.pvalue:.6e}; cohens_d={cohen_d:.6f}; df={len(diff) - 1}",
            }
        )

    kept_imgs = per_image_df[per_image_df["cohort"] == "kept"]
    r_aq = stats.pearsonr(
        kept_imgs["authenticity_mean_raw"], kept_imgs["quality_mean_raw"]
    )
    r_asd = stats.pearsonr(
        kept_imgs["authenticity_mean_raw"], kept_imgs["authenticity_sd_z"]
    )
    psych_rows.append(
        {
            "analysis": "kept_correlation",
            "metric": "authenticity_vs_quality_raw",
            "value": float(r_aq.statistic),
            "secondary_value": float(r_aq.pvalue),
            "tertiary_value": float(len(kept_imgs)),
            "notes": "Pearson r on kept per-image raw means",
        }
    )
    psych_rows.append(
        {
            "analysis": "kept_correlation",
            "metric": "authenticity_vs_sd_z",
            "value": float(r_asd.statistic),
            "secondary_value": float(r_asd.pvalue),
            "tertiary_value": float(len(kept_imgs)),
            "notes": "Pearson r between raw mean authenticity and z-scored inter-rater SD",
        }
    )
    for raw_col, label in (
        ("quality_mean_raw", "quality"),
        ("authenticity_mean_raw", "authenticity"),
    ):
        arr = kept_imgs[raw_col].to_numpy().reshape(-1, 1)
        g1 = GaussianMixture(n_components=1, random_state=42).fit(arr)
        g2 = GaussianMixture(n_components=2, random_state=42).fit(arr)
        bic1 = float(g1.bic(arr))
        bic2 = float(g2.bic(arr))
        psych_rows.append(
            {
                "analysis": "gmm_bimodality",
                "metric": label,
                "value": bic1 - bic2,
                "secondary_value": bic1,
                "tertiary_value": bic2,
                "notes": "value=delta_BIC (BIC1 - BIC2); positive favors 2-component GMM",
            }
        )

    return per_image_df, pd.DataFrame(psych_rows)


def _vectorized_pairwise_corr(flat_a: np.ndarray, flat_b: np.ndarray) -> np.ndarray:
    """Compute per-row Pearson correlation between two (N, D) arrays."""
    a_c = flat_a - flat_a.mean(axis=1, keepdims=True)
    b_c = flat_b - flat_b.mean(axis=1, keepdims=True)
    num = np.sum(a_c * b_c, axis=1)
    den = np.sqrt(np.sum(a_c * a_c, axis=1) * np.sum(b_c * b_c, axis=1))
    return np.where(den > 0.0, num / den, 0.0)


def _top_percent_masks(flat: np.ndarray, p: float) -> np.ndarray:
    """Return boolean mask of top-p% pixels per row matching ``top_percent_iou``."""
    n_pixels = flat.shape[1]
    k = int(np.ceil(p * n_pixels))
    kth_idx = n_pixels - k
    thresh = np.partition(flat, kth_idx, axis=1)[:, kth_idx : kth_idx + 1]
    return flat >= thresh


def _vectorized_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    """Compute per-row IoU between two precomputed boolean masks."""
    inter = np.logical_and(mask_a, mask_b).sum(axis=1)
    union = np.logical_or(mask_a, mask_b).sum(axis=1)
    return np.where(union > 0, inter / union, 0.0)


def compute_exp2_from_maps(
    outputs_dir: Path,
    predictions_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute within-arch consistency, across-arch similarity, and consistency correlations."""
    xai_root = outputs_dir / "Experiment_2_variants" / "XAI_Maps"
    manifest = json.loads(
        (xai_root / "test_samples_manifest.json").read_text(encoding="utf-8")
    )
    auth_scores = np.array(
        [float(item["authenticity_score"]) for item in manifest], dtype=float
    )
    manifest_indices = [int(item["global_csv_idx"]) for item in manifest]

    # Map image_index -> mean MAE across 10 variants for each architecture
    mae_by_arch: dict[str, np.ndarray] = {}
    for arch in CANONICAL_MODELS:
        disp = DISPLAY_NAMES[arch]
        sub = predictions_df[predictions_df["architecture"] == disp].copy()
        sub["abs_err"] = np.abs(sub["predicted_authenticity"] - sub["authenticity"])
        mean_err = sub.groupby("image_index")["abs_err"].mean()
        mae_by_arch[arch] = np.array(
            [float(mean_err.loc[idx]) for idx in manifest_indices]
        )

    within_rows: list[dict[str, Any]] = []
    across_rows: list[dict[str, Any]] = []
    corr_rows: list[dict[str, Any]] = []

    iou_thresholds = {"iou5": 0.05, "iou15": 0.15, "iou25": 0.25}
    iou_metric_names = {
        "iou5": "top_percent_iou_5",
        "iou15": "top_percent_iou_15",
        "iou25": "top_percent_iou_25",
    }

    for method in ("gradcam", "mpm", "lime"):
        method_dir = xai_root / METHOD_DIRS[method]
        prototypes: dict[str, np.ndarray] = {}
        n_images = len(manifest)

        for arch in CANONICAL_MODELS:
            logger.info("Computing within-arch %s consistency for %s...", method, arch)
            variant_arrays: list[np.ndarray] = []
            for k in range(1, 11):
                arr = np.load(method_dir / f"{arch}_exp1a_variant{k}_maps.npy")
                if arr.shape[1:] != (224, 224):
                    arr = uniform_heatmaps(arr, 224, 224)
                variant_arrays.append(arr.astype(np.float32, copy=False))

            prototypes[arch] = np.mean(np.stack(variant_arrays, axis=0), axis=0)
            flat_vars = [v.reshape(n_images, -1) for v in variant_arrays]
            precomputed_masks = {
                key: [_top_percent_masks(fv, p_val) for fv in flat_vars]
                for key, p_val in iou_thresholds.items()
            }

            pair_values: dict[str, list[np.ndarray]] = {
                "corr": [],
                "iou5": [],
                "iou15": [],
                "iou25": [],
            }
            for i, j in combinations(range(10), 2):
                pair_values["corr"].append(
                    _vectorized_pairwise_corr(flat_vars[i], flat_vars[j])
                )
                for key in iou_thresholds:
                    pair_values[key].append(
                        _vectorized_mask_iou(
                            precomputed_masks[key][i], precomputed_masks[key][j]
                        )
                    )

            for metric_key, arrays in pair_values.items():
                stacked = np.stack(arrays, axis=0)  # (45, 273)
                per_img_mean = np.mean(stacked, axis=0)  # (273,)
                sd_all = float(np.std(stacked, ddof=0))
                sd_img = float(np.std(per_img_mean, ddof=0))
                within_rows.append(
                    {
                        "architecture": arch,
                        "display_name": DISPLAY_NAMES[arch],
                        "short_name": SHORT_NAMES[arch],
                        "method": METHOD_LABELS[method],
                        "metric": metric_key,
                        "mean": float(np.mean(stacked)),
                        "sd_all": sd_all,
                        "sd_img": sd_img,
                        "sem_all": sd_all / np.sqrt(n_images),
                        "sem_img": sd_img / np.sqrt(n_images),
                        "n_images": n_images,
                        "n_pairs": len(arrays),
                    }
                )

                # Per-image correlations with authenticity MOS and MAE
                r_auth, p_auth = stats.pearsonr(per_img_mean, auth_scores)
                r_mae, p_mae = stats.pearsonr(per_img_mean, mae_by_arch[arch])
                for target_name, r_val, p_val in (
                    ("authenticity_mos", float(r_auth), float(p_auth)),
                    ("prediction_mae", float(r_mae), float(p_mae)),
                ):
                    corr_rows.append(
                        {
                            "target": target_name,
                            "architecture": arch,
                            "display_name": DISPLAY_NAMES[arch],
                            "method": METHOD_LABELS[method],
                            "consistency_metric": metric_key,
                            "pearson_r": r_val,
                            "p_value": p_val,
                            "n_images": n_images,
                        }
                    )

        # Across-architecture prototype comparisons
        logger.info("Computing across-arch %s prototype similarity...", method)
        flat_protos = {
            arch: prototypes[arch].reshape(n_images, -1) for arch in BETWEEN_ARCH_ORDER
        }
        for i, j in combinations(range(len(BETWEEN_ARCH_ORDER)), 2):
            arch_a = BETWEEN_ARCH_ORDER[i]
            arch_b = BETWEEN_ARCH_ORDER[j]

            metric_arrays: dict[str, np.ndarray] = {
                "correlation": _vectorized_pairwise_corr(
                    flat_protos[arch_a], flat_protos[arch_b]
                ),
                "ssim": np.array(
                    [
                        ssim(
                            prototypes[arch_a][idx],
                            prototypes[arch_b][idx],
                            data_range=2.0,
                        )
                        for idx in range(n_images)
                    ],
                    dtype=float,
                ),
            }
            for key, p_val in iou_thresholds.items():
                metric_arrays[iou_metric_names[key]] = np.array(
                    [
                        top_percent_iou(
                            prototypes[arch_a][idx], prototypes[arch_b][idx], p=p_val
                        )
                        for idx in range(n_images)
                    ],
                    dtype=float,
                )

            for metric_name, vals in metric_arrays.items():
                across_rows.append(
                    {
                        "method": method,
                        "metric": metric_name,
                        "arch_a": arch_a,
                        "arch_b": arch_b,
                        "display_a": MATRIX_NAMES[arch_a],
                        "display_b": MATRIX_NAMES[arch_b],
                        "mean": float(np.mean(vals)),
                        "sd": float(np.std(vals, ddof=0)),
                        "sd_sample": float(np.std(vals, ddof=1)),
                        "min": float(np.min(vals)),
                        "max": float(np.max(vals)),
                        "median": float(np.median(vals)),
                        "n_images": n_images,
                    }
                )

    corr_df = pd.DataFrame(corr_rows)
    # Apply BH-FDR across the 42 primary tests (7 archs x 3 methods x {corr, iou15}) per target
    corr_df["fdr_q_value"] = np.nan
    for target_name in ("authenticity_mos", "prediction_mae"):
        mask_42 = (corr_df["target"] == target_name) & (
            corr_df["consistency_metric"].isin(["corr", "iou15"])
        )
        pvals = corr_df.loc[mask_42, "p_value"].to_numpy()
        corr_df.loc[mask_42, "fdr_q_value"] = stats.false_discovery_control(
            pvals, method="bh"
        )
        for extra_metric in ("iou5", "iou25"):
            mask_extra = (corr_df["target"] == target_name) & (
                corr_df["consistency_metric"] == extra_metric
            )
            p_extra = corr_df.loc[mask_extra, "p_value"].to_numpy()
            corr_df.loc[mask_extra, "fdr_q_value"] = stats.false_discovery_control(
                p_extra, method="bh"
            )
    corr_df["sig_uncorrected"] = corr_df["p_value"] < 0.05
    corr_df["sig_fdr"] = corr_df["fdr_q_value"] < 0.05

    return pd.DataFrame(within_rows), pd.DataFrame(across_rows), corr_df


def build_exp1_exp3_and_partial_tables(
    outputs_dir: Path,
    within_df: pd.DataFrame,
    r_human: float,
) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Build performance, partial-correlation, stacking weights, LIME R2, cross-method, and rankings tables."""
    exp3_res = json.loads(
        (
            outputs_dir
            / "Experiment_3_ensemble/Results/experiment_3c_ensemble_results.json"
        ).read_text(encoding="utf-8")
    )
    exp3d_res = json.loads(
        (
            outputs_dir
            / "Experiment_3_ensemble/Results/experiment_3d_xai_consistency.json"
        ).read_text(encoding="utf-8")
    )
    stack_coeff = json.loads(
        (
            outputs_dir / "Experiment_3_ensemble/Weights/stacking_coefficients.json"
        ).read_text(encoding="utf-8")
    )
    cross_json = json.loads(
        (
            outputs_dir
            / "Experiment_2_variants/experiment_2b_cross_methods_prototypes_corr_iou.json"
        ).read_text(encoding="utf-8")
    )

    # 1. Performance table (Exp 1 + Exp 3)
    mpm_within = within_df[
        within_df["metric"].isin(["corr", "iou15"]) & (within_df["method"] == "MPM")
    ]
    perf_rows: list[dict[str, Any]] = []
    ordered_keys = list(CANONICAL_MODELS) + ["bagging", "stacking"]
    for key in ordered_keys:
        is_ens = key in ("bagging", "stacking")
        block = exp3_res[key] if is_ens else exp3_res["baseline_models"][key]
        variants = block["variants"]
        n_var = len(variants)

        def _stat(
            metric_name: str, variant_list: list[dict[str, Any]] = variants
        ) -> tuple[float, float, float]:
            vals = np.array([float(v[metric_name]) for v in variant_list], dtype=float)
            return float(vals.mean()), float(vals.std(ddof=1)), float(vals.std(ddof=0))

        rmse_m, rmse_s1, rmse_s0 = _stat("rmse")
        mse_m, mse_s1, _ = _stat("mse")
        mae_m, mae_s1, _ = _stat("mae")
        plcc_m, plcc_s1, plcc_s0 = _stat("plcc")
        srcc_m, srcc_s1, srcc_s0 = _stat("srcc")
        krcc_m, krcc_s1, _ = _stat("krcc")

        rel = float(block["prediction_reliability"])
        ceil = float(np.sqrt(r_human * rel))

        if is_ens:
            ens_sum = exp3d_res["within_ensemble_consistency"][key]["aggregated"]
            mpm_r_m = float(ens_sum["correlation"]["mean"])
            mpm_r_s = float(ens_sum["correlation"]["std"])
            mpm_i_m = float(ens_sum["top_percent_iou_15"]["mean"])
            mpm_i_s = float(ens_sum["top_percent_iou_15"]["std"])
            sd_level = "per_image"
        else:
            r_row = mpm_within[
                (mpm_within["architecture"] == key) & (mpm_within["metric"] == "corr")
            ].iloc[0]
            i_row = mpm_within[
                (mpm_within["architecture"] == key) & (mpm_within["metric"] == "iou15")
            ].iloc[0]
            mpm_r_m = float(r_row["mean"])
            mpm_r_s = float(r_row["sd_img"])
            mpm_i_m = float(i_row["mean"])
            mpm_i_s = float(i_row["sd_all"])
            sd_level = "all_pairs"

        perf_rows.append(
            {
                "architecture": key,
                "display_name": DISPLAY_NAMES[key],
                "short_name": SHORT_NAMES[key],
                "experiment": "Experiment 3" if is_ens else "Experiment 1",
                "is_ensemble": is_ens,
                "n_variants": n_var,
                "rmse_mean": rmse_m,
                "rmse_sd": rmse_s1,
                "rmse_sd_pop": rmse_s0,
                "mse_mean": mse_m,
                "mse_sd": mse_s1,
                "mae_mean": mae_m,
                "mae_sd": mae_s1,
                "plcc_mean": plcc_m,
                "plcc_sd": plcc_s1,
                "plcc_sd_pop": plcc_s0,
                "srcc_mean": srcc_m,
                "srcc_sd": srcc_s1,
                "srcc_sd_pop": srcc_s0,
                "krcc_mean": krcc_m,
                "krcc_sd": krcc_s1,
                "model_reliability": rel,
                "plcc_ceiling": ceil,
                "mpm_r_mean": mpm_r_m,
                "mpm_r_sd": mpm_r_s,
                "mpm_iou15_mean": mpm_i_m,
                "mpm_iou15_sd": mpm_i_s,
                "mpm_iou15_sd_level": sd_level,
            }
        )
    perf_df = pd.DataFrame(perf_rows)

    # 2. Partial correlations (Table 2: 7 models + Bagging + Stacking)
    preds = pd.read_csv(outputs_dir / "Quality_partial_correlation/predictions.csv")
    base_summary = pd.read_csv(
        outputs_dir / "Quality_partial_correlation/table_summary.csv"
    )
    partial_rows: list[dict[str, Any]] = []
    for row in base_summary.itertuples(index=False):
        partial_rows.append(
            {
                "architecture": next(
                    k for k, v in DISPLAY_NAMES.items() if v == row.architecture
                ),
                "display_name": row.architecture,
                "is_ensemble": False,
                "n_variants": int(row.n_variants),
                "r_a_pred_mean": float(row.r_A_pred_mean),
                "r_a_pred_sd": float(row.r_A_pred_sd),
                "r_q_pred_mean": float(row.r_Q_pred_mean),
                "r_q_pred_sd": float(row.r_Q_pred_sd),
                "partial_r_mean": float(row.partial_mean),
                "partial_r_sd": float(row.partial_sd),
                "partial_t": float(row.partial_t),
                "partial_p": float(row.partial_p),
                "partial_significant": bool(row.partial_significant),
            }
        )

    piv = preds.pivot(
        index=["variant", "image_index"],
        columns="architecture",
        values="predicted_authenticity",
    )
    meta_pred = preds[preds["architecture"] == "CLIP ViT-B/16"].set_index(
        ["variant", "image_index"]
    )[["authenticity", "quality"]]
    model_cols = [DISPLAY_NAMES[m] for m in stack_coeff["model_order"]]

    def _pcorr(r_xy: float, r_xz: float, r_yz: float) -> float:
        return float((r_xy - r_xz * r_yz) / np.sqrt((1.0 - r_xz**2) * (1.0 - r_yz**2)))

    for mode in ("bagging", "stacking"):
        mode_vals: list[tuple[float, float, float]] = []
        for variant_info in stack_coeff["variants"]:
            k = int(variant_info["variant_idx"])
            x_mat = piv.loc[k, model_cols].to_numpy()
            y_a = meta_pred.loc[k, "authenticity"].to_numpy()
            y_q = meta_pred.loc[k, "quality"].to_numpy()
            if mode == "bagging":
                y_hat = x_mat.mean(axis=1)
            else:
                w = np.asarray(variant_info["weights"], dtype=float)
                b = float(variant_info["intercept"])
                y_hat = x_mat @ w + b
            r_a = float(stats.pearsonr(y_a, y_hat).statistic)
            r_q = float(stats.pearsonr(y_q, y_hat).statistic)
            r_aq = float(stats.pearsonr(y_a, y_q).statistic)
            mode_vals.append((r_a, r_q, _pcorr(r_a, r_aq, r_q)))

        arr = np.array(mode_vals, dtype=float)
        t_res = stats.ttest_1samp(arr[:, 2], popmean=0.0)
        partial_rows.append(
            {
                "architecture": mode,
                "display_name": DISPLAY_NAMES[mode],
                "is_ensemble": True,
                "n_variants": len(mode_vals),
                "r_a_pred_mean": float(arr[:, 0].mean()),
                "r_a_pred_sd": float(arr[:, 0].std(ddof=1)),
                "r_q_pred_mean": float(arr[:, 1].mean()),
                "r_q_pred_sd": float(arr[:, 1].std(ddof=1)),
                "partial_r_mean": float(arr[:, 2].mean()),
                "partial_r_sd": float(arr[:, 2].std(ddof=1)),
                "partial_t": float(t_res.statistic),
                "partial_p": float(t_res.pvalue),
                "partial_significant": bool(t_res.pvalue < 0.05),
            }
        )
    partial_df = pd.DataFrame(partial_rows)

    # 3. Stacking weights (Table A.7)
    total_abs = sum(abs(float(w)) for w in stack_coeff["mean_weights"].values())
    weight_rows: list[dict[str, Any]] = []
    for arch in stack_coeff["model_order"]:
        w_m = float(stack_coeff["mean_weights"][arch])
        w_s = float(stack_coeff["std_weights"][arch])
        weight_rows.append(
            {
                "term": arch,
                "display_name": DISPLAY_NAMES[arch],
                "is_intercept": False,
                "weight_mean": w_m,
                "weight_sd": w_s,
                "relative_weight_pct": 100.0 * w_m / total_abs
                if total_abs > 0
                else 0.0,
            }
        )
    weight_rows.sort(key=lambda r: r["weight_mean"], reverse=True)
    weight_rows.append(
        {
            "term": "intercept",
            "display_name": "Intercept",
            "is_intercept": True,
            "weight_mean": float(stack_coeff["mean_intercept"]),
            "weight_sd": float(stack_coeff["std_intercept"]),
            "relative_weight_pct": np.nan,
        }
    )
    weights_df = pd.DataFrame(weight_rows)

    # 4. LIME fidelity R^2 (Table A.4)
    lime_rows: list[dict[str, Any]] = []
    for arch, vals in cross_json["lime_r2_summary"].items():
        lime_rows.append(
            {
                "architecture": arch,
                "display_name": DISPLAY_NAMES[arch],
                "r2_mean": float(vals["mean"]),
                "r2_sd": float(vals["std"]),
                "r2_median": float(vals["median"]),
                "r2_min": float(vals["min"]),
                "r2_max": float(vals["max"]),
                "n_variants": int(vals["n_variants"]),
                "n_fits": int(vals["n_fits"]),
            }
        )
    lime_df = (
        pd.DataFrame(lime_rows)
        .sort_values("r2_mean", ascending=False)
        .reset_index(drop=True)
    )

    # 5. Cross-method prototype agreement (Table A.8)
    cross_pairs = cross_json["cross_methods_pairs"]
    cross_rows: list[dict[str, Any]] = []
    for arch in (
        "vgg19",
        "vgg16",
        "efficientnetb3",
        "densenet161",
        "resnet152",
        "barlowtwins",
        "clip_vit_b16",
    ):
        for pair_name in ("gradcam_vs_mpm", "gradcam_vs_lime", "mpm_vs_lime"):
            arch_sum = cross_pairs[pair_name][arch]["summary"]
            corr_stats = arch_sum["correlation"]["0_vs_1"]
            iou_stats = arch_sum["top_percent_iou_15"]["0_vs_1"]
            cross_rows.append(
                {
                    "architecture": arch,
                    "display_name": DISPLAY_NAMES[arch],
                    "method_pair": pair_name,
                    "corr_mean": float(corr_stats["mean"]),
                    "corr_sd": float(corr_stats["std"]),
                    "iou15_mean": float(iou_stats["mean"]),
                    "iou15_sd": float(iou_stats["std"]),
                }
            )
    cross_df = pd.DataFrame(cross_rows)

    # 6. Across-architecture stimulus rankings (Fig 6, A.7, A.8)
    ranking_frames: list[pd.DataFrame] = []
    agr_dir = outputs_dir / "Experiment_2_variants/Plots/agreement_figures"
    for method_key, subdir in (
        ("gradcam", "GradCAM"),
        ("mpm", "MPM"),
        ("lime", "LIME"),
    ):
        csv_file = (
            agr_dir / subdir / f"{method_key}_across_architecture_agreement_ranking.csv"
        )
        if csv_file.is_file():
            rdf = pd.read_csv(csv_file)
            rdf.insert(0, "method", method_key)
            ranking_frames.append(rdf)
    rankings_df = (
        pd.concat(ranking_frames, ignore_index=True)
        if ranking_frames
        else pd.DataFrame()
    )

    return perf_df, partial_df, weights_df, lime_df, cross_df, rankings_df


def run_extract(
    outputs_dir: Path,
    dataset_dir: Path,
    scores_dir: Path,
    output_dir: Path,
    staging_dir: Path | None,
    reuse_exp2_staging: bool = False,
) -> None:
    """Extract all paper result tables from raw compute-host outputs."""
    if staging_dir is not None:
        staging_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir.mkdir(parents=True, exist_ok=True)

    def _flush(name: str, df: pd.DataFrame) -> None:
        if staging_dir is not None:
            out_csv = staging_dir / f"{name}.csv"
            df.to_csv(out_csv, index=False)
            logger.info("Wrote staging CSV %s (%d rows)", out_csv, len(df))
        else:
            out_pq = output_dir / f"{name}.parquet"
            df.to_parquet(out_pq, index=False)
            logger.info("Wrote Parquet %s (%d rows)", out_pq, len(df))

    _flush("model_metadata", pd.DataFrame(MODEL_METADATA_ROWS))

    per_image_df, psych_df = build_dataset_ratings_and_psychometrics(
        dataset_dir, scores_dir
    )
    _flush("dataset_per_image_ratings", per_image_df)
    _flush("dataset_psychometrics", psych_df)

    r_human_row = psych_df[
        (psych_df["analysis"] == "split_half_reliability")
        & (psych_df["metric"] == "authenticity")
    ].iloc[0]
    r_human = float(r_human_row["secondary_value"])

    within_staging = (
        staging_dir / "exp2_within_arch_consistency.csv"
        if staging_dir is not None
        else None
    )
    if reuse_exp2_staging and within_staging is not None and within_staging.is_file():
        within_df = pd.read_csv(within_staging)
        logger.info("Reused existing %s (%d rows)", within_staging, len(within_df))
    else:
        preds_df = pd.read_csv(
            outputs_dir / "Quality_partial_correlation/predictions.csv"
        )
        within_df, across_df, corr_df = compute_exp2_from_maps(outputs_dir, preds_df)
        _flush("exp2_within_arch_consistency", within_df)
        _flush("exp2_across_arch_similarity", across_df)
        _flush("exp2_consistency_correlations", corr_df)

    perf_df, partial_df, weights_df, lime_df, cross_df, rankings_df = (
        build_exp1_exp3_and_partial_tables(outputs_dir, within_df, r_human)
    )
    _flush("exp1_exp3_performance", perf_df)
    _flush("exp1_exp3_partial_correlations", partial_df)
    _flush("exp3_stacking_weights", weights_df)
    _flush("exp2_lime_fidelity", lime_df)
    _flush("exp2_cross_method_agreement", cross_df)
    _flush("exp2_across_arch_stimulus_rankings", rankings_df)


def convert_staging_to_parquet(staging_dir: Path, output_dir: Path) -> None:
    """Convert CSV staging files into Parquet files under ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(staging_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No staging CSVs found in {staging_dir}")
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        out_pq = output_dir / f"{csv_path.stem}.parquet"
        df.to_parquet(out_pq, index=False)
        logger.info("Converted %s -> %s (%d rows)", csv_path.name, out_pq, len(df))


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("extract", "from-staging"),
        default="extract",
        help="Extraction mode: 'extract' from raw outputs or 'from-staging' CSVs.",
    )
    parser.add_argument("--outputs-dir", type=Path, default=REPO_ROOT / "Outputs")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--scores-dir", type=Path, default=DEFAULT_SCORES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument(
        "--reuse-exp2-staging",
        action="store_true",
        help="Reuse already-flushed Exp2 staging CSVs instead of recomputing .npy maps.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    if args.mode == "from-staging":
        if args.staging_dir is None:
            raise ValueError("--staging-dir is required with --mode from-staging")
        convert_staging_to_parquet(args.staging_dir, args.output_dir)
    else:
        run_extract(
            outputs_dir=args.outputs_dir,
            dataset_dir=args.dataset_dir,
            scores_dir=args.scores_dir,
            output_dir=args.output_dir,
            staging_dir=args.staging_dir,
            reuse_exp2_staging=args.reuse_exp2_staging,
        )


if __name__ == "__main__":
    main()
