#!/bin/bash
#SBATCH --job-name=exp1_models
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=all-compute-gpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00

# SLURM batch script for Experiment 1 (Model Training, Pruning, and Testing).
# Trains 10 random variants across all 7 architectures, performs activation-importance
# pruning, and evaluates all models on the held-out test split.
#
# Prepare beforehand on the login node (compute jobs have no internet):
#   - `mkdir -p logs` in the submit directory
#   - pre-built `.venv`, dataset in `Image_Authenticity_prediction/Dataset/AIGCIQA2023`,
#     and pre-cached Torch/HuggingFace backbone weights
# Custom CLI arguments can be passed via `sbatch scripts/slurm/run_experiment_one.slurm <args>`.

set -euo pipefail

# --- 1. Validated /scratch staging on c31 ---
if [[ -z "${USER:-}" || "${USER:-}" == */* || ! "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]]; then
    echo "Invalid user identity or SLURM_JOB_ID; scratch cleanup disabled." >&2
    exit 2
fi
readonly SCRATCH="/scratch/$USER/$SLURM_JOB_ID"
mkdir -p "$SCRATCH"

cleanup_scratch() {
    local expected="/scratch/$USER/$SLURM_JOB_ID"
    if [[ "${SCRATCH:-}" != "$expected" ]]; then
        echo "Cleanup refused for unexpected path: ${SCRATCH:-<not set>}" >&2
        return 0
    fi
    echo "[Cleanup] Removing local NVMe scratch: $expected"
    rm -rf -- "$SCRATCH"
}
trap cleanup_scratch EXIT

echo "=========================================================="
echo "HPC Cluster - Experiment 1 Execution"
echo "=========================================================="
echo "Job ID:          $SLURM_JOB_ID"
echo "Node:            $(hostname)"
echo "CPUs allocated:  $SLURM_CPUS_PER_TASK"
echo "GPU allocated:   ${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi -L || true
echo "=========================================================="

# --- 2. Environment modules & thread pinning ---
source /opt/ohpc/admin/lmod/lmod/init/bash
source /etc/profile.d/zz-ohpc-modulepath.sh
module purge

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

# --- 3. Activate Project .venv ---
source "$SLURM_SUBMIT_DIR/.venv/bin/activate"

# --- 4. Stage Dataset to local NVMe /scratch ---
DATA_SRC="${DATA_DIR:-$SLURM_SUBMIT_DIR/Image_Authenticity_prediction/Dataset/AIGCIQA2023}"
if [ ! -d "$DATA_SRC" ]; then
    echo "Input not found: $DATA_SRC (prepare it on the login node)" >&2
    exit 2
fi
mkdir -p "$SCRATCH/Dataset/AIGCIQA2023"
echo "Staging dataset to $SCRATCH/Dataset/AIGCIQA2023..."
cp -a "$DATA_SRC/." "$SCRATCH/Dataset/AIGCIQA2023/"
export DATASET_ROOT="$SCRATCH"

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs \
    Outputs/Experiment_1_variants/Weights \
    Outputs/Experiment_1_variants/Ranking_arrays \
    Outputs/Experiment_1_variants/Ranking_Plots \
    Outputs/Experiment_1_variants/Training_Plots \
    Outputs/Experiment_1_variants/Training_History \
    Outputs/Experiment_1_variants/Test_Results

# --- 5. Execute Experiment 1 ---
if [ $# -eq 0 ]; then
    echo "Running full Experiment 1 pipeline (--train --prune --test) across all models..."
    srun python -m Image_Authenticity_prediction experiment-one --train --prune --test
else
    echo "Running with custom arguments: $@"
    srun python -m Image_Authenticity_prediction experiment-one "$@"
fi

echo "Experiment 1 execution completed successfully."
