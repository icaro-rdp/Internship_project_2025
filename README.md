# Image Authenticity Prediction

A comprehensive deep learning framework for predicting human judgments of image authenticity and understanding model behavior through explainability methods. This project investigates how diverse neural architectures (supervised CNNs, self-supervised representations, and multimodal Vision Transformers) perceive AI-generated versus natural imagery, with a focus on human alignment, quality-vs.-authenticity disentanglement, and explanation identifiability.

## 📋 Table of Contents

- [Image Authenticity Prediction](#image-authenticity-prediction)
  - [📋 Table of Contents](#-table-of-contents)
  - [🔍 Overview](#-overview)
  - [📚 Documentation](#-documentation)
  - [🚀 Quick Start](#-quick-start)
    - [Installation](#installation)
    - [Dataset Setup & Exclusions](#dataset-setup--exclusions)
  - [💡 Usage](#-usage)
    - [Basic Commands](#basic-commands)
    - [Python API](#python-api)
  - [🤖 Available Models](#-available-models)
  - [📊 Dataset](#-dataset)
  - [🤝 Contributing](#-contributing)
  - [📄 License](#-license)
  - [🙏 Acknowledgments](#-acknowledgments)

## 🔍 Overview

This research project investigates image authenticity prediction using multiple deep learning architectures, analyzing how different models perceive, ensemble, and explain judgments of AI-generated content. The work focuses on four key areas:

**1. Model Performance, Architecture Comparison & Ensembling**

- Evaluates 7 active vision architectures (6 CNNs + CLIP ViT-B/16 Vision Transformer) across 10 independent random-seed variants each
- Compares supervised ImageNet CNNs, self-supervised (Barlow Twins), and multimodal vision-language (CLIP ViT-B/16) backbones
- Evaluates variant-aligned 7-model **Bagging** and **Stacking** ensembles reusing unpruned Experiment 1A checkpoints (ADR-0005)

**2. Model Explainability & Consistency Analysis**

- Implements **Grad-CAM**, **Multiscale Pixel Masking (MPM)**, and **GPU-vectorized LIME** for visual explanations
- Measures **within-architecture consistency** across seeds, **across-architecture consistency** via prototype heatmaps, and **cross-method alignment**
- Supports DIPSEN HPC SLURM execution (`--cluster-computing`) and publication-ready figure reproduction scripts

**3. Behavioral Alignment & Quality Disentanglement**

- Computes the **Human Noise Ceiling** via split-half reliability across individual participant ratings
- Analyzes **Quality vs. Authenticity** perceptual dissociation across quantile and equal-width deciles as well as partial correlations

**4. Network Optimization & Feature Analysis (Legacy / Optional)**

- Supports validation-based feature map pruning (greedy and negative-impact) and channel-level importance ranking

## 📚 Documentation

Complete documentation for this project:

- **[CONTEXT.md](CONTEXT.md)** - Canonical domain glossary and behavioral/modeling terminology
- **[docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md)** - Setup instructions, dataset structure, import patterns, and troubleshooting
- **[docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)** - Detailed project architecture and module organization
- **[docs/QUICK_REFERENCE.md](docs/QUICK_REFERENCE.md)** - Command reference and common operations
- **[DATASET_EXCLUSIONS.md](Image_Authenticity_prediction/Dataset/AIGCIQA2023/DATASET_EXCLUSIONS.md)** - Dataset filtering criteria, prompt taxonomy, and reproduction manifest
- **[docs/adr/](docs/adr/)** - Architecture Decision Records (ADRs 0001–0006)
- **Technical Reports**:
  - [EXPERIMENT_1_TECHNICAL_REPORT.md](Image_Authenticity_prediction/main/Experiments/EXPERIMENT_1_TECHNICAL_REPORT.md) - Training, pruning, and evaluation
  - [EXPERIMENT_2_TECHNICAL_REPORT.md](Image_Authenticity_prediction/main/Experiments/EXPERIMENT_2_TECHNICAL_REPORT.md) - Explainability methods (Grad-CAM, MPM, LIME) and consistency comparison
  - [EXPERIMENT_3_TECHNICAL_REPORT.md](Image_Authenticity_prediction/main/Experiments/EXPERIMENT_3_TECHNICAL_REPORT.md) - Variant-aligned 7-model ensembles and MPM attribution
- **Experiment Results Summaries**:
  - [Experiment 1: CLIP ViT-B/16 Results](docs/experiments/experiment_1_clip_vit_b16_results.md)
  - [Experiment 2: XAI Consistency Results](docs/experiments/experiment_2_xai_consistency_results.md)
  - [Experiment 3: Ensembles & XAI Results](docs/experiments/experiment_3_ensembles_and_xai_results.md)
- **Project Tracking**: Tracked via GitHub issues (see [docs/agents/issue-tracker.md](docs/agents/issue-tracker.md))

**New to the project?** Start with [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md) and [CONTEXT.md](CONTEXT.md).

## 🚀 Quick Start

### Installation

This project uses **[uv](https://docs.astral.sh/uv/)** with Python 3.12+ for dependency management and execution (`pyproject.toml` and `uv.lock`):

```bash
# Install all project dependencies into the managed virtual environment
uv sync

# Optional: include Jupyter notebook extras
uv sync --extra jupyter

# Run the unit test suite (CPU / fast tests)
uv run pytest -m "not slow and not gpu"
```

### Dataset Setup & Exclusions

The dataset annotations and exclusion manifests are tracked directly in git under `Image_Authenticity_prediction/Dataset/AIGCIQA2023/`. Large image assets (`Image/`) and individual participant scores (`Single_score/` / `Single_scores/`) are git-ignored.

- **Tracked Annotations**: [`real_images_annotations.csv`](Image_Authenticity_prediction/Dataset/AIGCIQA2023/real_images_annotations.csv) (1,368 retained images across 57 prompts and 6 generative models).
- **Full Exclusion Rationale & Manifest**: See [`DATASET_EXCLUSIONS.md`](Image_Authenticity_prediction/Dataset/AIGCIQA2023/DATASET_EXCLUSIONS.md) and [`prompt_exclusion_manifest.csv`](Image_Authenticity_prediction/Dataset/AIGCIQA2023/prompt_exclusion_manifest.csv) for the exact prompt-level criteria behind the 43 excluded prompts (1,032 images).
- **Reproduction Test**: Verify dataset partitioning and consistency with `uv run pytest tests/test_dataset_exclusions.py`.

To run visual training or evaluations, place the raw AIGCIQA2023 images into:
`Image_Authenticity_prediction/Dataset/AIGCIQA2023/Image/allimg/`

See [docs/SETUP_GUIDE.md#git-ignored-directories](docs/SETUP_GUIDE.md#-git-ignored-directories) for additional setup details.

## 💡 Usage

### Basic Commands

All commands can be run via `uv run python -m Image_Authenticity_prediction` (or `uv run image-authenticity`):

```bash
# Train a single model
uv run python -m Image_Authenticity_prediction train --model vgg16 --epochs 50

# Evaluate a trained checkpoint
uv run python -m Image_Authenticity_prediction evaluate --model vgg16 --weights path/to/weights.pth

# Experiment 1: Multi-variant training, pruning, and testing
uv run python -m Image_Authenticity_prediction experiment-one --train --prune --test

# Experiment 2: XAI heatmap generation (gradcam, mpm, lime, both, or all) & comparison
uv run python -m Image_Authenticity_prediction experiment-two --xai-methods all --run-comparison
uv run python -m Image_Authenticity_prediction experiment-two --xai-methods mpm --cluster-computing

# Experiment 3: Variant-aligned 7-model Bagging & Stacking ensembles (reuses Exp 1A weights & Exp 2 MPM maps by default)
uv run python -m Image_Authenticity_prediction experiment-three --strategy all
uv run python -m Image_Authenticity_prediction experiment-three --strategy bagging --no-heatmaps

# Behavioral & psychometric analyses
uv run python -m Image_Authenticity_prediction descriptive-qa --bin-strategy both
uv run python -m Image_Authenticity_prediction noise-ceiling --n-splits 20
```

### Reproducing Paper Figures & Tables

All quantitative manuscript results are stored as tidy Parquet tables under [`Outputs/paper/data/`](Outputs/paper/data/) (ADR-0006), allowing all non-image figures and all LaTeX tables to be regenerated locally without model checkpoints or raw participant files:

```bash
# Generate all manuscript LaTeX tables into Outputs/paper/tables/
uv run python scripts/python/tables/generate_paper_tables.py

# Regenerate quantitative paper figures into Outputs/paper/figures/
uv run python scripts/python/figures/generate_experiment_two_pipeline_image.py
uv run python scripts/python/figures/plot_auth_quality.py
uv run python scripts/python/figures/generate_exp1_exp3_performance_figure.py
uv run python scripts/python/figures/generate_within_arch_profile_figure.py
uv run python scripts/python/figures/generate_across_arch_similarity_figure.py --paper-only
uv run python scripts/python/figures/generate_removed_vs_kept_hist_figure.py
```

Image-overlay figures (Figures 6, 7, A.2, A.3, A.7, A.8) read raw AIGCIQA2023 images and Experiment 2/3 `.npy` attribution maps on compute hosts where the dataset is mounted (`scripts/python/figures/`).

SLURM submission scripts for the DIPSEN HPC cluster live in [`scripts/slurm/`](scripts/slurm/), and Python scripts are organized under [`scripts/python/`](scripts/python/) (`data/`, `tables/`, and `figures/`).

### Python API

```python
from Image_Authenticity_prediction.main.Models import (
    CLIPViTAuthenticityPredictor,
    VGG16AuthenticityPredictor,
)
from Image_Authenticity_prediction.main.data import CLIP_DATASET, IMAGENET_DATASET
from Image_Authenticity_prediction.main.train import train_model

# Initialize and train
model = VGG16AuthenticityPredictor(freeze_backbone=True)
clip_model = CLIPViTAuthenticityPredictor(freeze_backbone=True)
# ... training code
```

**For detailed usage, see:**

- [docs/QUICK_REFERENCE.md](docs/QUICK_REFERENCE.md) - CLI commands, imports, and code snippets
- [EXPERIMENT_1_TECHNICAL_REPORT.md](Image_Authenticity_prediction/main/Experiments/EXPERIMENT_1_TECHNICAL_REPORT.md) - Experiment 1 details
- [EXPERIMENT_2_TECHNICAL_REPORT.md](Image_Authenticity_prediction/main/Experiments/EXPERIMENT_2_TECHNICAL_REPORT.md) - Experiment 2 details
- [EXPERIMENT_3_TECHNICAL_REPORT.md](Image_Authenticity_prediction/main/Experiments/EXPERIMENT_3_TECHNICAL_REPORT.md) - Experiment 3 details

## 🤖 Available Models

All models use transfer learning with frozen pretrained backbones and custom regression heads for continuous authenticity score prediction.

| Model               | CLI Key        | Input Size | Status                       |
| ------------------- | -------------- | ---------- | ---------------------------- |
| **VGG16**           | `vgg16`        | 224×224    | ✅ Active                    |
| **VGG19**           | `vgg19`        | 224×224    | ✅ Active                    |
| **ResNet-152**      | `resnet152`    | 224×224    | ✅ Active                    |
| **DenseNet-161**    | `densenet161`  | 300×300    | ✅ Active                    |
| **EfficientNet-B3** | `efficientnetb3` | 224×224  | ✅ Active                    |
| **BarlowTwins**     | `barlowtwins`  | 224×224    | ✅ Active (Self-Supervised)  |
| **CLIP ViT-B/16**   | `clip_vit_b16` | 224×224    | ✅ Active (Vision Transformer) |
| **InceptionV3**     | `inceptionv3`  | 299×299    | ⚠️ Not used in experiments\* |

\*InceptionV3 is implemented in the package but excluded from Experiments 1–3 due to incompatibility with the current feature-map pruning method.

## 📊 Dataset

Uses the **AIGCIQA2023** dataset with Mean Opinion Scores (MOS) for image authenticity, quality, and correspondence.

To focus strictly on natural image realism rather than stylized or impossible content, 43 prompts (1,032 images) were excluded at the prompt level, retaining 57 prompts (1,368 images) of natural scenes and real-world entities.

See **[DATASET_EXCLUSIONS.md](Image_Authenticity_prediction/Dataset/AIGCIQA2023/DATASET_EXCLUSIONS.md)** for complete exclusion criteria, taxonomy, and reproduction manifests.

**Directory Structure:**

```
Image_Authenticity_prediction/Dataset/
├── AIGCIQA2023/
│   ├── DATASET_EXCLUSIONS.md          # Exclusion rationale and reproduction guide
│   ├── prompt_exclusion_manifest.csv  # Complete 100-prompt status and criteria
│   ├── real_images_annotations.csv    # 1,368 retained image annotations (tracked in git)
│   ├── removed_images_details.csv     # Full metadata of all 1,032 excluded images
│   ├── removed_images_summary.csv     # Aggregated category/challenge counts
│   ├── removed_images.txt             # Paths of all 1,032 excluded images
│   └── Image/                         # Image files (gitignored media)
│       └── allimg/ (0.png, ...)
└── Single_score/                      # Individual participant scores (25 CSVs, gitignored)
```

## 🤝 Contributing

Research project by Icaro Re Depaolini as part of thesis work at CiMEC, University of Trento.

For questions or contributions, please contact the project maintainer via [GitHub](https://github.com/icaro-rdp/Internship_project_2025).

## 📄 License

Academic research project. Contact authors for usage permissions.

## 🙏 Acknowledgments

- Pretrained models from PyTorch, torchvision, and Hugging Face Transformers (OpenAI CLIP ViT-B/16)
- BarlowTwins implementation from Facebook Research
- AIGCIQA2023 dataset authors
- CiMEC, University of Trento

---

**Author**: Icaro Re Depaolini  
**Institution**: CiMEC, University of Trento  
**Version**: v2.1.0  
**Last Updated**: Dec 2026
