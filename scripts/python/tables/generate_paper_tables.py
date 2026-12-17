"""Generate all quantitative manuscript LaTeX tables from paper Parquet files."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from Image_Authenticity_prediction.main.Utils.paper_style import (
    PAPER_DATA_DIR,
    PAPER_TABLES_DIR,
    load_paper_parquet,
)

logger = logging.getLogger(__name__)

METHOD_ORDER = ("Grad-CAM", "MPM", "LIME")


def _fmt_signed(val: float, decimals: int = 2) -> str:
    """Format signed float with phantom minus alignment for LaTeX tables."""
    rounded = round(float(val), decimals)
    if abs(rounded) < 10 ** (-decimals) / 2:
        rounded = 0.0
    txt = f"{abs(rounded):.{decimals}f}"
    if rounded < 0:
        return f"$-{txt}$"
    return f"$\\phantom{{-}}{txt}$"


def _fmt_explicit_signed_pm(mean: float, sd: float, decimals: int = 2) -> str:
    """Format explicit + / - mean +/- SD for LaTeX math cells."""
    rounded = round(float(mean), decimals)
    sign = "-" if rounded < 0 else "+"
    return f"${sign}{abs(rounded):.{decimals}f} \\pm {sd:.{decimals}f}$"


def render_partial_correlations_table(df: pd.DataFrame) -> str:
    """Render Table 2 (Experiment 1 & 3 partial correlations)."""
    base_rows = df[~df["is_ensemble"]]
    ens_rows = df[df["is_ensemble"]]

    def _row_str(row: pd.Series) -> str:
        star = "^*" if bool(row["partial_significant"]) else ""
        return (
            f"{row['display_name']} & "
            f"${row['r_a_pred_mean']:.2f} \\pm {row['r_a_pred_sd']:.2f}$ & "
            f"${row['r_q_pred_mean']:.2f} \\pm {row['r_q_pred_sd']:.2f}$ & "
            f"${row['partial_r_mean']:.2f}{star} \\pm {row['partial_r_sd']:.2f}$ \\\\"
        )

    lines = [
        r"\begin{table}[t!]",
        r"\centering",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabularx}{\linewidth}{l *{3}{>{\centering\arraybackslash}X}}",
        r"\toprule",
        r"\textbf{Architecture} & \textbf{$r(A,\hat{A})$} (PLCC) & \textbf{$r(Q,\hat{A})$} & \textbf{Partial $r(A,\hat{A}\mid Q)$} \\",
        r"\midrule",
        *[_row_str(r) for _, r in base_rows.iterrows()],
        r"\midrule",
        *[_row_str(r) for _, r in ens_rows.iterrows()],
        r"\bottomrule",
        r"\end{tabularx}",
        r"\caption{\textbf{Experiment 1 and Experiment 3 - The relation between authenticity predictions and quality ratings.} Correlations between true authenticity scores ($A$), predicted authenticity scores ($\hat{A}$), and true quality scores ($Q$) across model and ensemble variants. Entries are mean $\pm$ SD across 10 variants per architecture or ensemble. The partial correlation indicates the residual correlation between true and predicted authenticity after partialling out $Q$ from both. Stars (*) indicate that the mean partial correlation differs significantly from zero (one-sample $t$-test against zero, $p < 0.05$).}",
        r"\label{tab:partialCorrelations}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def render_consistency_correlations_table(df: pd.DataFrame, *, target: str) -> str:
    """Render Table 3 (authenticity_mos) or Table A.6 (prediction_mae)."""
    sub = df[df["target"] == target].copy()
    arch_order = (
        "CLIP ViT-B/16",
        "Barlow Twins",
        "ResNet152",
        "DenseNet161",
        "EfficientNetB3",
        "VGG19",
        "VGG16",
    )

    body_lines: list[str] = []
    for arch_name in arch_order:
        cells = [arch_name]
        for method in METHOD_ORDER:
            for metric in ("corr", "iou15"):
                match = sub[
                    (sub["display_name"] == arch_name)
                    & (sub["method"] == method)
                    & (sub["consistency_metric"] == metric)
                ].iloc[0]
                val = float(match["pearson_r"])
                uncorr = bool(match["sig_uncorrected"])
                fdr = bool(match["sig_fdr"])
                if target == "authenticity_mos":
                    rounded = round(val, 2)
                    abs_txt = f"{abs(rounded):.2f}"
                    sign = "-" if rounded < 0 else r"\phantom{-}"
                    inner = f"\\mathbf{{{abs_txt}}}" if uncorr else abs_txt
                    star = r"\rlap{$^{*}$}" if fdr else ""
                    cells.append(f"${sign}{inner}${star}")
                else:
                    rounded = round(val, 2)
                    if abs(rounded) < 0.005:
                        txt = "0.00"
                    else:
                        sign = "-" if rounded < 0 else "+"
                        txt = f"{sign}{abs(rounded):.2f}"
                    cells.append(f"$\\mathbf{{{txt}}}$" if uncorr else f"${txt}$")
        body_lines.append(" & ".join(cells) + r" \\")

    if target == "authenticity_mos":
        caption = (
            r"\caption{\textbf{Experiment 2 - Within-architecture explanation consistency correlates with human authenticity ratings in several architectures.} "
            r"Pearson correlations across $N=273$ test images between per-image consistency (mean pairwise Pearson $r$ and Top-$15\%$ IoU) and human authenticity MOS. "
            r"Bold indicates $p < 0.05$ uncorrected; stars (*) indicate survival after BH-FDR correction across the 42 tests reported ($q < 0.05$).}"
        )
        label = r"\label{tab:consistency_human}"
    else:
        caption = (
            r"\caption{\textbf{Explanation consistency does not reliably predict image-level prediction error.} "
            r"Pearson correlations across $N=273$ test images between per-image consistency (Pearson $r$ and Top-$15\%$ IoU) and mean absolute prediction error (MAE). "
            r"Bold indicates $p < 0.05$ uncorrected; no correlation survives BH-FDR correction across the 42 tests ($q \ge 0.14$; similarly across Top-$5\%$ and Top-$25\%$ IoU).}"
        )
        label = r"\label{tab:consistency_vs_error}"

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabularx}{\linewidth}{l *{6}{>{\centering\arraybackslash}X}}",
        r"\toprule",
        r"\textbf{Architecture} & \multicolumn{2}{c}{\textbf{Grad-CAM}} & \multicolumn{2}{c}{\textbf{MPM}} & \multicolumn{2}{c}{\textbf{LIME}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r" & Corr. & IoU@15\% & Corr. & IoU@15\% & Corr. & IoU@15\% \\",
        r"\midrule",
        *body_lines,
        r"\bottomrule",
        r"\end{tabularx}",
        caption,
        label,
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def render_baseline_and_ceiling_table(df: pd.DataFrame) -> str:
    """Render Table A.1 (Experiment 1 predictive performance and reliability)."""
    base = df[~df["is_ensemble"]].copy()
    best_rmse = base["rmse_mean"].min()
    best_plcc = base["plcc_mean"].max()
    best_srcc = base["srcc_mean"].max()
    best_rel = base["model_reliability"].max()
    best_ceil = base["plcc_ceiling"].max()

    rows: list[str] = []
    for _, r in base.iterrows():
        rmse_s = f"{r['rmse_mean']:.2f} \\pm {r['rmse_sd']:.2f}"
        plcc_s = f"{r['plcc_mean']:.2f} \\pm {r['plcc_sd']:.2f}"
        srcc_s = f"{r['srcc_mean']:.2f} \\pm {r['srcc_sd']:.2f}"
        rel_s = f"{r['model_reliability']:.2f}"
        ceil_s = f"{r['plcc_ceiling']:.2f}"
        if r["rmse_mean"] == best_rmse:
            rmse_s = f"\\bm{{{rmse_s}}}"
        if r["plcc_mean"] == best_plcc:
            plcc_s = f"\\bm{{{plcc_s}}}"
        if r["srcc_mean"] == best_srcc:
            srcc_s = f"\\bm{{{srcc_s}}}"
        if r["model_reliability"] == best_rel:
            rel_s = f"\\bm{{{rel_s}}}"
        if r["plcc_ceiling"] == best_ceil:
            ceil_s = f"\\bm{{{ceil_s}}}"
        rows.append(
            f"{r['display_name']} & ${rmse_s}$ & ${plcc_s}$ & ${srcc_s}$ & ${rel_s}$ & ${ceil_s}$ \\\\"
        )

    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabularx}{\linewidth}{l *{5}{>{\centering\arraybackslash}X}}",
            r"\toprule",
            r"& \multicolumn{3}{c}{\textbf{Prediction metrics}} & \multicolumn{2}{c}{\textbf{Reliability}} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
            r"\textbf{Architecture} & \textbf{RMSE} & \textbf{PLCC} & \textbf{SRCC} & \textbf{Model reliability} & \textbf{PLCC Ceiling} \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\caption{\textbf{Experiment 1 - Predictive performance and reliability across architectures.} Mean $\pm$ SD across the 10 random variants. Models were trained to minimize \textrm{MSE}; best performance is in bold. \textrm{PLCC}: Pearson linear correlation coefficient. \textrm{SRCC}: Spearman rank correlation coefficient. Model reliability: mean pairwise Pearson correlation between test-set prediction vectors across variants (45 pairs). \textrm{PLCC} ceiling: estimated upper bound on single-instance correlation with human \textrm{MOS}. \textsc{Barlow Twins} denotes a ResNet-50 backbone trained with the Barlow Twins self-supervised objective (Section~\ref{sec:backbones}).}",
            r"\label{tab:baseline_and_ceiling}",
            r"\end{table}",
            "",
        ]
    )


def render_ensemble_accuracy_table(df: pd.DataFrame) -> str:
    """Render Table A.2 (Experiment 3 ensembles vs. single models)."""
    ens = df[df["is_ensemble"]].copy()
    base = df[~df["is_ensemble"]].copy()
    best_rmse = df["rmse_mean"].min()
    best_plcc = df["plcc_mean"].max()
    best_srcc = df["srcc_mean"].max()

    def _fmt_row(r: pd.Series) -> str:
        is_ens = bool(r["is_ensemble"])
        name = f"\\textbf{{{r['display_name']}}}" if is_ens else str(r["display_name"])
        sd_col_rmse = "rmse_sd_pop" if is_ens else "rmse_sd"
        rmse_s = f"{r['rmse_mean']:.2f} \\pm {r[sd_col_rmse]:.2f}"
        plcc_s = f"{r['plcc_mean']:.2f} \\pm {r['plcc_sd']:.2f}"
        srcc_s = f"{r['srcc_mean']:.2f} \\pm {r['srcc_sd']:.2f}"
        if r["rmse_mean"] == best_rmse:
            rmse_s = f"\\bm{{{rmse_s}}}"
        if r["plcc_mean"] == best_plcc:
            plcc_s = f"\\bm{{{plcc_s}}}"
        if r["srcc_mean"] == best_srcc:
            srcc_s = f"\\bm{{{srcc_s}}}"
        dagger = r"^\dagger" if not is_ens else ""
        return (
            f"{name} & ${rmse_s}$ & ${plcc_s}$ & ${srcc_s}$ & "
            f"${r['mpm_r_mean']:.2f} \\pm {r['mpm_r_sd']:.2f}$ & "
            f"${r['mpm_iou15_mean']:.2f} \\pm {r['mpm_iou15_sd']:.2f}{dagger}$ \\\\"
        )

    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} l *{5}{c}}",
            r"\toprule",
            r"& \multicolumn{3}{c}{\textbf{Prediction metrics}} & \multicolumn{2}{c}{\textbf{MPM consistency}} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
            r"\textbf{Architecture / Ensemble} & \textbf{RMSE} & \textbf{PLCC} & \textbf{SRCC} & $\bm{r}$ & \textbf{IoU@15\%} \\",
            r"\midrule",
            *[_fmt_row(r) for _, r in ens.iterrows()],
            r"\midrule",
            *[_fmt_row(r) for _, r in base.iterrows()],
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{Experiment 3 - Multi-architecture ensembles outperform all individual models on the held-out test set.} Mean $\pm$ SD across the 10 variants for predictive metrics (RMSE, PLCC, SRCC). The rightmost columns report within-model / within-ensemble MPM consistency (Pearson $r$ and top-15\% IoU across 45 variant pairs, averaged per image over $273$ test images). $^\dagger$For single-model IoU, SD is across all $12{,}285$ image-pair comparisons rather than across the $273$ per-image means. Bold numerical entries indicate the best value for each prediction metric.}",
            r"\label{tab:ensemble_accuracy}",
            r"\end{table}",
            "",
        ]
    )


def render_gradcam_layers_table(meta_df: pd.DataFrame) -> str:
    """Render Table A.3 (Target layers for Grad-CAM attribution)."""
    order = (
        "clip_vit_b16",
        "barlowtwins",
        "resnet152",
        "densenet161",
        "efficientnetb3",
        "vgg16",
        "vgg19",
    )
    by_arch = meta_df.set_index("architecture")
    rows = [
        f"{by_arch.loc[a, 'display_name']} & \\texttt{{{str(by_arch.loc[a, 'gradcam_target_layer']).replace('_', r'\_')}}} \\\\"
        for a in order
    ]
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} ll}",
            r"\toprule",
            r"\textbf{Architecture} & \textbf{Target Layer} \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{Target layers for Grad-CAM attribution.} Module paths of the deepest convolutional layer (or final transformer layer normalization for CLIP) used to extract Grad-CAM maps for each architecture. Note that Barlow Twins relies on non-supervised training implemented over a ResNet-50 backbone.}",
            r"\label{tab:gradcam_target_layers}",
            r"\end{table}",
            "",
        ]
    )


def render_lime_fidelity_table(df: pd.DataFrame) -> str:
    """Render Table A.4 (LIME surrogate fidelity by architecture)."""
    rows = [
        f"{r['display_name']} & ${r['r2_mean']:.3f} \\pm {r['r2_sd']:.3f}$ & ${r['r2_min']:.3f}\\text{{--}}{r['r2_max']:.3f}$ \\\\"
        for _, r in df.iterrows()
    ]
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\begin{tabularx}{\linewidth}{l *{2}{>{\centering\arraybackslash}X}}",
            r"\toprule",
            r"\textbf{Architecture} & \textbf{$R^2$ (mean $\pm$ SD)} & \textbf{min--max} \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\caption{\textbf{LIME surrogate fidelity by architecture.} For each architecture, we report the locality-weighted $R^2$ of the surrogate fit vs. the predictions of the original model, aggregated across all explained images and variants.}",
            r"\label{tab:supmat_lime_r2_by_arch}",
            r"\end{table}",
            "",
        ]
    )


def render_reg_head_table(meta_df: pd.DataFrame) -> str:
    """Render Table A.5 (Regression head architectures and trainable param counts)."""
    sorted_df = meta_df.sort_values("reg_head_params", ascending=True)
    rows = [
        f"{r['display_name']} & ${str(r['regression_head_arch']).replace('->', r'\rightarrow')}$ & {int(r['reg_head_params']):,}".replace(
            ",", "{,}"
        )
        + r" \\"
        for _, r in sorted_df.iterrows()
    ]
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}} l l r}",
            r"\toprule",
            r"\textbf{Architecture} & \textbf{Regression head} & \textbf{\# Reg head params} \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{\textbf{Regression head architectures and trainable parameter counts.} Each head maps the frozen backbone's output to a scalar authenticity score.}",
            r"\label{tab:app_RegParamCount}",
            r"\end{table}",
            "",
        ]
    )


def render_stacking_weights_table(df: pd.DataFrame) -> str:
    """Render Table A.7 (Ridge meta-learner weights)."""
    arch_rows = df[~df["is_intercept"]]
    intercept_row = df[df["is_intercept"]].iloc[0]
    rows = [
        f"{r['display_name']} & {_fmt_explicit_signed_pm(r['weight_mean'], r['weight_sd'])} & ${r['relative_weight_pct']:.1f}\\%$ \\\\"
        for _, r in arch_rows.iterrows()
    ]
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\begin{tabularx}{\linewidth}{l *{2}{>{\centering\arraybackslash}X}}",
            r"\toprule",
            r"\textbf{Architecture} & \textbf{Mean Weight $\pm$ SD} & \textbf{Relative Weight (\%)} \\",
            r"\midrule",
            *rows,
            r"\midrule",
            f"Intercept & ${intercept_row['weight_mean']:.2f} \\pm {intercept_row['weight_sd']:.2f}$ & --- \\\\",
            r"\bottomrule",
            r"\end{tabularx}",
            r"\caption{\textbf{Ridge regression meta-learner weights for the Stacking Ensemble.} Mean and standard deviation of learned Level-1 coefficients across the 10 validation splits ($N=136$ each) with regularization parameter $\alpha=1.0$. All architectures have positive mean weights, confirming positive synergy across diverse visual representations.}",
            r"\label{tab:stacking_weights}",
            r"\end{table}",
            "",
        ]
    )


def render_cross_method_table(df: pd.DataFrame) -> str:
    """Render Table A.8 (Cross-method explanation agreement across prototypes)."""
    arch_order = (
        "VGG19",
        "VGG16",
        "EfficientNetB3",
        "DenseNet161",
        "ResNet152",
        "Barlow Twins",
        "CLIP ViT-B/16",
    )
    pair_order = ("gradcam_vs_mpm", "gradcam_vs_lime", "mpm_vs_lime")
    rows: list[str] = []
    for arch in arch_order:
        cells = [arch]
        for pair in pair_order:
            match = df[(df["display_name"] == arch) & (df["method_pair"] == pair)].iloc[
                0
            ]
            cells.append(_fmt_explicit_signed_pm(match["corr_mean"], match["corr_sd"]))
            cells.append(f"${match['iou15_mean']:.2f} \\pm {match['iou15_sd']:.2f}$")
        rows.append(" & ".join(cells) + r" \\")

    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{2.5pt}",
            r"\begin{tabularx}{\linewidth}{l *{6}{>{\centering\arraybackslash}X}}",
            r"\toprule",
            r"\textbf{Architecture} & \multicolumn{2}{c}{\textbf{Grad-CAM vs.\ MPM}} & \multicolumn{2}{c}{\textbf{Grad-CAM vs.\ LIME}} & \multicolumn{2}{c}{\textbf{MPM vs.\ LIME}} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
            r" & Corr.\ ($r$) & IoU@15\% & Corr.\ ($r$) & IoU@15\% & Corr.\ ($r$) & IoU@15\% \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\caption{\textbf{Cross-method explanation agreement across architecture prototypes.} Pairwise spatial agreement between Grad-CAM, MPM, and LIME prototype heatmaps (averaged across 10 variants per architecture) evaluated on the $273$ held-out test images. Values report mean $\pm$ SD across images.}",
            r"\label{tab:cross_method_correlation}",
            r"\end{table}",
            "",
        ]
    )


def generate_all_tables(
    data_dir: Path = PAPER_DATA_DIR,
    output_dir: Path = PAPER_TABLES_DIR,
) -> list[Path]:
    """Generate all manuscript LaTeX tables from Parquet files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    perf_df = load_paper_parquet("exp1_exp3_performance", data_dir=data_dir)
    partial_df = load_paper_parquet("exp1_exp3_partial_correlations", data_dir=data_dir)
    corr_df = load_paper_parquet("exp2_consistency_correlations", data_dir=data_dir)
    lime_df = load_paper_parquet("exp2_lime_fidelity", data_dir=data_dir)
    weights_df = load_paper_parquet("exp3_stacking_weights", data_dir=data_dir)
    cross_df = load_paper_parquet("exp2_cross_method_agreement", data_dir=data_dir)
    meta_df = load_paper_parquet("model_metadata", data_dir=data_dir)

    table_specs: dict[str, str] = {
        "tab_partial_correlations.tex": render_partial_correlations_table(partial_df),
        "tab_consistency_human.tex": render_consistency_correlations_table(
            corr_df, target="authenticity_mos"
        ),
        "tab_baseline_and_ceiling.tex": render_baseline_and_ceiling_table(perf_df),
        "tab_ensemble_accuracy.tex": render_ensemble_accuracy_table(perf_df),
        "tab_gradcam_target_layers.tex": render_gradcam_layers_table(meta_df),
        "tab_lime_r2_by_arch.tex": render_lime_fidelity_table(lime_df),
        "tab_reg_head_params.tex": render_reg_head_table(meta_df),
        "tab_consistency_vs_error.tex": render_consistency_correlations_table(
            corr_df, target="prediction_mae"
        ),
        "tab_stacking_weights.tex": render_stacking_weights_table(weights_df),
        "tab_cross_method_correlation.tex": render_cross_method_table(cross_df),
    }

    written: list[Path] = []
    for filename, tex_content in table_specs.items():
        out_path = output_dir / filename
        out_path.write_text(tex_content, encoding="utf-8")
        logger.info("Wrote LaTeX table %s", out_path)
        written.append(out_path)
    return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PAPER_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=PAPER_TABLES_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    generate_all_tables(data_dir=args.data_dir, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
