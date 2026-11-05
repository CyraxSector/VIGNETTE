#!/bin/bash -l
#SBATCH --job-name=vignette
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --qos=normal
#SBATCH --output=logs/%x_%A_%a.out

# One manifest entry per array task, from the repository root on the cluster:
#   mkdir -p logs && sbatch --array=0-<N-1>%16 hpc/run_array.sbatch <manifest.json>
# A finished run (run.json present) is skipped, so a failed or cut-off array can be resubmitted as it is.
set -euo pipefail
umask 077

MANIFEST=${1:?usage: sbatch --array=0-N hpc/run_array.sbatch manifest.json}
BUNDLE=${VIGNETTE_BUNDLE:-$HOME/vignette/bundle}
RUNS=${VIGNETTE_RUNS:-$HOME/vignette/runs}

# The environment was created from this Python module (ULHPC iris); PyTorch and its CUDA libraries come from pip
module load lang/Python/3.11.5-GCCcore-13.2.0
source "${VIGNETTE_VENV:-$HOME/venvs/vignette}/bin/activate"

cd "$SLURM_SUBMIT_DIR"
python train_topics.py --manifest "$MANIFEST" --task_id "$SLURM_ARRAY_TASK_ID" \
    --bundle_dir "$BUNDLE" --runs_dir "$RUNS" --device cuda
