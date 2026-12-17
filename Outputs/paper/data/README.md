# Paper Results Store (`Outputs/paper/data/`)

Version-controlled Parquet tables containing the quantitative results reported in the manuscript (ADR-0006). Heavy artifacts (model checkpoints, per-variant `(273, 224, 224)` `.npy` attribution maps, and individual participant `Single_scores/` files) remain on compute hosts.

| File | Scope | Paper Figures / Tables |
| :--- | :--- | :--- |
| `dataset_per_image_ratings.parquet` | 2,400 images (Kept + Removed MOS, raw 1–5 means, `authenticity_sd_z`) | Fig 2, Fig A.1, Sec 5.1 |
| `dataset_psychometrics.parquet` | Split-half reliabilities, noise ceilings, paired t-tests, GMM ΔBIC | Sec 4.1, Sec 5.1 |
| `model_metadata.parquet` | Backbone paradigms, Grad-CAM target layers, regression head params | Table A.3, Table A.5 |
| `exp1_exp3_performance.parquet` | 7 base models + Bagging/Stacking metrics, reliability, ceiling, MPM | Fig 3, Table A.1, Table A.2 |
| `exp1_exp3_partial_correlations.parquet` | `r(A, A_hat)`, `r(Q, A_hat)`, partial `r(A, A_hat \| Q)`, one-sample t-tests | Table 2 |
| `exp2_within_arch_consistency.parquet` | Within-architecture consistency (`corr`, `iou5`, `iou15`, `iou25`) | Fig 4 |
| `exp2_across_arch_similarity.parquet` | Across-architecture prototype similarity (`correlation`, `ssim`, `iou5/15/25`) | Fig 5, Fig A.4, Fig A.5, Fig A.6 |
| `exp2_cross_method_agreement.parquet` | Cross-method prototype agreement (`Grad-CAM`, `MPM`, `LIME`) | Table A.8 |
| `exp2_consistency_correlations.parquet` | Per-image consistency vs. Authenticity MOS and MAE + BH-FDR `q` | Table 3, Table A.6 |
| `exp2_lime_fidelity.parquet` | LIME local surrogate weighted $R^2$ summary by architecture | Table A.4 |
| `exp3_stacking_weights.parquet` | Ridge meta-learner weights and intercept across 10 validation splits | Table A.7 |
| `exp2_across_arch_stimulus_rankings.parquet` | Per-stimulus across-architecture correlation rankings ($N = 273 \times 3$) | Fig 6, Fig A.7, Fig A.8 |
