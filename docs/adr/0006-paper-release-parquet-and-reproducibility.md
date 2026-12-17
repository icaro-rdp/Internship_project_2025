---
status: accepted
---

# Paper-Only Parquet Results Store and Reproducibility Boundary

To make every manuscript table and figure reproducible from version-controlled repository files without bloating git with multi-gigabyte model weights, per-variant attribution `.npy` arrays, or private individual participant ratings, we commit aggregated paper-level metrics and per-image rating summaries as Parquet files under `Outputs/paper/data/`, generated LaTeX tables under `Outputs/paper/tables/`, and manuscript figures under `Outputs/paper/figures/`.

## Considered Options

- **Keep raw JSON/CSV experiment dumps in git (Rejected)**: Raw Experiment 2 comparisons, 70 model checkpoints, and `(273, 224, 224)` attribution maps exceed git size limits and mix exploratory runs with manuscript claims.
- **Hardcode numbers inside plotting scripts (Rejected)**: Duplicates rounded numbers across scripts and makes tables and figures drift out of sync.
- **Require compute-host `Single_scores/` and `Outputs/Experiment_*` on every machine (Rejected)**: Prevents lightweight verification and regeneration of statistical plots and LaTeX tables on local laptops.

## Consequences

- `Outputs/paper/data/`, `Outputs/paper/tables/`, and `Outputs/paper/figures/` are the only subdirectories under `Outputs/` tracked by git.
- All non-image manuscript figures and all LaTeX tables read directly from `Outputs/paper/data/*.parquet` via a shared `paper_style` visualization utility.
- Image-dependent qualitative figures (Figures 6, 7, A.2, A.3, A.7, A.8) continue to read raw AIGCIQA2023 images and `.npy` attribution maps on compute hosts that hold the dataset, while their final manuscript `.pdf` outputs are synced in `Outputs/paper/figures/`.
- Individual participant ratings (`Single_scores/`) remain strictly off-repo; only per-image aggregated statistics (`dataset_per_image_ratings.parquet`) are committed.
