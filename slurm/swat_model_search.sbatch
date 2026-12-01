#!/bin/bash
#SBATCH --job-name=swat_search
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:1
#SBATCH --array=0-33%3
#SBATCH --time=03:00:00
#SBATCH --mail-type=FAIL
#SBATCH --output=slurm.swat_search.%A_%a.out
#SBATCH --error=slurm.swat_search.%A_%a.err

# Hyperparameter search of the SWAT-CLEAN detectors. Array element i trains the i-th
# configuration (0-based, comments and empty lines not counted) of the grid file with
# one training seed, by exactly the command that trained the reference detectors
# (slurm/swat_chrono_seeds.sbatch): chronological split, same threshold grid, F1 with
# FPR <= 0.05 on the tuning part of the test file.
#   sbatch slurm/swat_model_search.sbatch                              # the whole grid, seed 7
#   sbatch --array=4 slurm/swat_model_search.sbatch                    # one configuration
#   sbatch --array=4,12 --export=ALL,SEED=21 slurm/swat_model_search.sbatch   # other seeds
# GRID=<file> replaces slurm/model_search_grid.txt. Run: search_<tag>_s<seed>, model in
# models/<run>/, log in outputs/<run>/training.log; a run whose model .json exists is
# skipped. Table of all runs: python3 -m tools.model_search_summary

set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the folder sbatch was called from: the repository root
IMAGE="$REPO/sip.sif"
GRID="${GRID:-$REPO/slurm/model_search_grid.txt}"
SEED="${SEED:-7}"

LINE=$(grep -v '^[[:space:]]*#' "$GRID" | grep -v '^[[:space:]]*$' | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
if [[ -z "$LINE" ]]; then echo "ERROR: no configuration $SLURM_ARRAY_TASK_ID in $GRID"; exit 1; fi
read -r TAG MODEL ARGS <<< "$LINE"
RUN_NAME="search_${TAG}_s${SEED}"

GPU_IDS="${CUDA_VISIBLE_DEVICES:-}"
if [[ -z "$GPU_IDS" || "$GPU_IDS" == "-1" || "$GPU_IDS" == "NoDevFiles" ]]; then
    echo "ERROR: Slurm did not assign a GPU"; exit 1
fi
if compgen -G "$REPO/models/$RUN_NAME/*.json" > /dev/null; then
    echo "SKIP: models/$RUN_NAME already trained"; exit 0
fi
echo "RUN_NAME=$RUN_NAME MODEL=$MODEL ARGS=$ARGS HOST=$(hostname) GPU=$GPU_IDS START=$(date -Is)"

mkdir -p "$REPO/outputs/$RUN_NAME" "$REPO/models/$RUN_NAME" "$REPO/plots/$RUN_NAME" "$REPO/npys/$RUN_NAME"
git -C "$REPO" rev-parse HEAD > "$REPO/outputs/$RUN_NAME/git_commit.txt"
git -C "$REPO" diff > "$REPO/outputs/$RUN_NAME/code_changes.patch"

/usr/bin/apptainer exec \
    --nv \
    --bind "$REPO:$REPO" \
    --pwd "$REPO" \
    --env "PYTHONPATH=$REPO" \
    --env "CUDA_VISIBLE_DEVICES=$GPU_IDS" \
    --env "TF_FORCE_GPU_ALLOW_GROWTH=true" \
    --env "TF_XLA_FLAGS=--tf_xla_auto_jit=0" \
    --env "MPLBACKEND=Agg" \
    --env "PYTHONUNBUFFERED=1" \
    "$IMAGE" \
    python3 -u main_train.py \
        "$MODEL" SWAT-CLEAN \
        --run_name "$RUN_NAME" \
        --gpus "$GPU_IDS" \
        --seed "$SEED" \
        --train_params_epochs 100 \
        $ARGS \
        --detect_params_metrics F1 \
        --detect_params_max_fpr 0.05 \
        --detect_params_percentile 0.98 0.99 0.995 0.999 0.9995 0.9999 \
        --detect_params_windows 1 3 5 10 20 30 \
    2>&1 | tee "$REPO/outputs/$RUN_NAME/training.log"

echo "$RUN_NAME FINISHED $(date -Is)"
