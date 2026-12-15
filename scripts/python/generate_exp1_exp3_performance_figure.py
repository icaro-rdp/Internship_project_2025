"""Reproduce the combined Experiment 1 and Experiment 3 performance figure."""

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_OUTPUTS_ROOT = Path(__file__).resolve().parents[2] / "Outputs"
DEFAULT_OUTPUT_DIR = DEFAULT_OUTPUTS_ROOT / "paper" / "figures"

DEFAULT_INDIVIDUAL: dict[str, list[tuple[float, float]]] = {
    "CLIP ViT-B/16": [(6.02, 0.04), (0.73, 0.01), (0.75, 0.01)],
    "Barlow Twins": [(7.10, 0.11), (0.62, 0.01), (0.63, 0.01)],
    "DenseNet161": [(7.48, 0.22), (0.63, 0.02), (0.62, 0.02)],
    "VGG19": [(8.52, 0.36), (0.56, 0.03), (0.59, 0.03)],
    "VGG16": [(8.62, 0.43), (0.54, 0.03), (0.57, 0.03)],
    "EfficientNetB3": [(8.82, 0.26), (0.50, 0.02), (0.51, 0.03)],
    "ResNet152": [(9.85, 0.39), (0.51, 0.02), (0.53, 0.02)],
}

DEFAULT_COMBINED: dict[str, list[tuple[float, float]]] = {
    **DEFAULT_INDIVIDUAL,
    "Bagging Ensemble": [(5.91, 0.10), (0.75, 0.01), (0.75, 0.01)],
    "Stacking Ensemble": [(5.54, 0.10), (0.77, 0.01), (0.77, 0.01)],
}


def read_results_from_outputs(
    outputs_dir: Path,
) -> tuple[dict[str, list[tuple[float, float]]], dict[str, list[tuple[float, float]]]] | None:
    """Load Experiment 1 and Experiment 3 metrics from Outputs/ if available.

    Expects a CSV at ``Outputs/Experiment_3_ensemble/ensemble_performance_summary.csv``
    with columns: ``model``, ``rmse_mean``, ``rmse_std``, ``plcc_mean``,
    ``plcc_std``, ``srcc_mean``, ``srcc_std``.
    """
    summary_path = (
        outputs_dir / "Experiment_3_ensemble" / "ensemble_performance_summary.csv"
    )
    if not summary_path.exists():
        return None

    combined: dict[str, list[tuple[float, float]]] = {}
    with summary_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            combined[row["model"].strip()] = [
                (float(row["rmse_mean"]), float(row["rmse_std"])),
                (float(row["plcc_mean"]), float(row["plcc_std"])),
                (float(row["srcc_mean"]), float(row["srcc_std"])),
            ]
    ensembles = {"Bagging Ensemble", "Stacking Ensemble"}
    individual = {k: v for k, v in combined.items() if k not in ensembles}
    return individual, combined


def read_metrics(source: str, label: str) -> dict[str, list[tuple[float, float]]]:
    """Return one row of three (mean, SD) pairs per model in manuscript order."""
    table = source.split(r"\label{" + label + "}", 1)[0].rsplit(r"\begin{table}", 1)[1]
    result: dict[str, list[tuple[float, float]]] = {}
    for line in table.splitlines():
        columns = line.split("&")
        if len(columns) != 6:
            continue
        values = [
            re.search(r"(\d+\.\d+)\s*\\pm\s*(\d+\.\d+)", column)
            for column in columns[1:4]
        ]
        if all(values):
            model = re.sub(r"\\textbf\{([^}]+)\}", r"\1", columns[0]).strip()
            result[model] = [
                (float(v.group(1)), float(v.group(2))) for v in values if v is not None
            ]
    return result


def plot_performance(
    individual: dict[str, list[tuple[float, float]]],
    combined: dict[str, list[tuple[float, float]]],
    output: Path,
    color: bool = False,
) -> None:
    """Plot seven individual models and two ensembles in three metric panels.

    Each input row holds (mean, SD) pairs for RMSE, PLCC, and SRCC.
    """
    assert len(individual) == 7 and len(combined) == 9
    assert all(combined[name] == values for name, values in individual.items())
    ensembles = ("Bagging Ensemble", "Stacking Ensemble")
    rows = [*individual.values(), *(combined[name] for name in ensembles)]
    positions = [1, 2, 3, 4, 5, 6, 7, 9.65, 10.65]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "xtick.major.size": 3,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 4.0), sharey=True)
    fig.subplots_adjust(left=0.185, right=0.985, top=0.885, bottom=0.16, wspace=0.23)
    headers = [
        ("RMSE", (5, 10.5), [5, 6, 7, 8, 9, 10]),
        ("PLCC", (0.45, 0.815), [0.5, 0.6, 0.7, 0.8]),
        ("SRCC", (0.45, 0.815), [0.5, 0.6, 0.7, 0.8]),
    ]
    for index, (axis, (metric, limits, ticks)) in enumerate(
        zip(axes, headers, strict=True)
    ):
        axis.annotate(
            "ABC"[index],
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, 8),
            textcoords="offset points",
            fontsize=11,
            weight="bold",
            ha="left",
            va="bottom",
        )
        axis.set_xlabel(metric)
        axis.set_xticks(ticks)
        axis.set_xlim(limits)
        axis.set_ylim(11.25, -0.45)
        axis.set_yticks(positions)
        axis.tick_params(axis="y", labelleft=index == 0, left=index == 0, pad=4)
        axis.axhline(7.7, color=".55", linewidth=0.6, linestyle="--", zorder=0)
        for position, row in zip(positions, rows, strict=True):
            mean, sd = row[index]
            is_ensemble = position > 8
            point_color = ("#D55E00" if is_ensemble else "#0072B2") if color else "black"
            face_color = point_color if color else ("white" if is_ensemble else "black")
            axis.errorbar(
                mean,
                position,
                xerr=sd,
                fmt="D" if is_ensemble else "o",
                color=point_color,
                markerfacecolor=face_color,
                markersize=3.7 if is_ensemble else 3.1,
                elinewidth=0.95,
                capsize=2,
                zorder=3,
            )
    axes[0].set_yticks(positions, [*individual, "Bagging", "Stacking"])
    for heading, row in [("Experiment 1", 0), ("Experiment 3", 8.6)]:
        axes[0].text(
            -0.04,
            row,
            heading,
            transform=axes[0].get_yaxis_transform(),
            ha="right",
            va="center",
            color="black",
            fontsize=10,
            weight="bold",
        )

    assert all(len(axis.containers) == 9 for axis in axes)
    assert [axis.get_xlabel() for axis in axes] == ["RMSE", "PLCC", "SRCC"]
    for suffix in (".svg", ".pdf"):
        out_path = output.with_suffix(suffix)
        fig.savefig(out_path, facecolor="white", bbox_inches="tight", pad_inches=0.1)
        print(f"Wrote {out_path}")
    plt.close(fig)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manuscript",
        type=Path,
        default=None,
        help="Optional LaTeX source with tab:baseline_and_ceiling and tab:ensemble_accuracy",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=DEFAULT_OUTPUTS_ROOT,
        help="Root Outputs directory containing Experiment_3_ensemble results",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the SVG and PDF outputs",
    )
    parser.add_argument(
        "--color",
        action="store_true",
        help="Render in color (#0072B2 for Experiment 1, #D55E00 for Experiment 3)",
    )
    args = parser.parse_args()
    if args.manuscript is not None:
        source = args.manuscript.read_text(encoding="utf-8")
        individual = read_metrics(source, "tab:baseline_and_ceiling")
        combined = read_metrics(source, "tab:ensemble_accuracy")
    elif (loaded := read_results_from_outputs(args.outputs_dir)) is not None:
        individual, combined = loaded
    else:
        individual = DEFAULT_INDIVIDUAL
        combined = DEFAULT_COMBINED

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = "exp1_exp3_performance_color" if args.color else "exp1_exp3_performance"
    output = args.output_dir / stem
    plot_performance(individual, combined, output, color=args.color)


if __name__ == "__main__":
    main()
