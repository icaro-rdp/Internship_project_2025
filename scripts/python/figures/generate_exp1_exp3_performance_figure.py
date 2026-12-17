"""Reproduce Figure 3: combined Experiment 1 and Experiment 3 performance figure."""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Image_Authenticity_prediction.main.Utils.paper_style import (
    PAPER_DATA_DIR,
    PAPER_FIGURES_DIR,
    load_paper_parquet,
    paper_style_context,
    save_paper_figure,
)

logger = logging.getLogger(__name__)


def load_performance_from_parquet(
    data_dir: Path = PAPER_DATA_DIR,
) -> tuple[dict[str, list[tuple[float, float]]], dict[str, list[tuple[float, float]]]]:
    """Load Experiment 1 and Experiment 3 metrics from ``exp1_exp3_performance.parquet``."""
    df = load_paper_parquet("exp1_exp3_performance", data_dir=data_dir)
    combined: dict[str, list[tuple[float, float]]] = {}
    individual: dict[str, list[tuple[float, float]]] = {}
    for _, row in df.iterrows():
        name = str(row["display_name"])
        is_ens = bool(row["is_ensemble"])
        rmse_sd = float(row["rmse_sd_pop"] if is_ens else row["rmse_sd"])
        entry = [
            (float(row["rmse_mean"]), rmse_sd),
            (float(row["plcc_mean"]), float(row["plcc_sd"])),
            (float(row["srcc_mean"]), float(row["srcc_sd"])),
        ]
        combined[name] = entry
        if not is_ens:
            individual[name] = entry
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
    formats: Sequence[str] = ("pdf",),
) -> list[Path]:
    """Plot seven individual models and two ensembles in three metric panels.

    Each input row holds (mean, SD) pairs for RMSE, PLCC, and SRCC.
    """
    assert len(individual) == 7 and len(combined) == 9
    assert all(combined[name] == values for name, values in individual.items())
    ensembles = ("Bagging Ensemble", "Stacking Ensemble")
    rows = [*individual.values(), *(combined[name] for name in ensembles)]
    positions = [1, 2, 3, 4, 5, 6, 7, 9.65, 10.65]
    headers = [
        ("RMSE", (5, 10.5), [5, 6, 7, 8, 9, 10]),
        ("PLCC", (0.45, 0.815), [0.5, 0.6, 0.7, 0.8]),
        ("SRCC", (0.45, 0.815), [0.5, 0.6, 0.7, 0.8]),
    ]

    with paper_style_context(font_size=9.0):
        fig, axes = plt.subplots(1, 3, figsize=(9.2, 4.0), sharey=True)
        fig.subplots_adjust(
            left=0.185, right=0.985, top=0.885, bottom=0.16, wspace=0.23
        )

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
                point_color = (
                    ("#D55E00" if is_ensemble else "#0072B2") if color else "black"
                )
                face_color = (
                    point_color if color else ("white" if is_ensemble else "black")
                )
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
        return save_paper_figure(fig, output, formats=formats, pad_inches=0.1)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PAPER_DATA_DIR,
        help="Directory holding exp1_exp3_performance.parquet.",
    )
    parser.add_argument(
        "--manuscript",
        type=Path,
        default=None,
        help="Optional LaTeX source override with tab:baseline_and_ceiling and tab:ensemble_accuracy.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PAPER_FIGURES_DIR,
        help="Directory for generated figure outputs.",
    )
    parser.add_argument(
        "--color",
        action="store_true",
        help="Render in color (#0072B2 for Experiment 1, #D55E00 for Experiment 3).",
    )
    parser.add_argument("--formats", nargs="+", default=["pdf"])
    args = parser.parse_args(argv)

    if args.manuscript is not None:
        source = args.manuscript.read_text(encoding="utf-8")
        individual = read_metrics(source, "tab:baseline_and_ceiling")
        combined = read_metrics(source, "tab:ensemble_accuracy")
    else:
        individual, combined = load_performance_from_parquet(args.data_dir)

    stem = "exp1_exp3_performance_color" if args.color else "exp1_exp3_performance"
    plot_performance(
        individual,
        combined,
        args.output_dir / stem,
        color=args.color,
        formats=args.formats,
    )


if __name__ == "__main__":
    main()
