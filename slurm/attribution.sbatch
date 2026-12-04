#!/bin/bash
#SBATCH --job-name=attribution
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=24:00:00
#SBATCH --mail-type=FAIL
#SBATCH --output=slurm.attribution.%A_%a.out
#SBATCH --error=slurm.attribution.%A_%a.err

# Attribution of the detectors' alarms to the manipulated features (attribution/README.md):
# every attack of the test file, methods MSE SM SG IG EG LEMNA and the references VALUE ZSCORE RANDOM,
# early, best-guess and practical timing (attribution/EVALUATION.md).
# One detector per array task (in the order of $MODELS); without --array, all in a row.
#   sbatch --array=0-17 slurm/attribution.sbatch                    # the 18 swatchrono_* detectors
#   sbatch --array=0-5 --export=ALL,MODELS="models/swatchrono_*_s7",METHODS="MSE SM IG" slurm/attribution.sbatch
#   sbatch --export=ALL,MODELS=models/swatchrono_cnn_s7,SERIES=outputs/adversarial/.../changed_rows.npz \
#       slurm/attribution.sbatch                                     # attribution under attack
# Results: $OUT/<model>/<dataset>/<clean | series>/{ranks.csv,summary.csv,scores_*.npz,config.json,log.txt};
# python3 -m tools.attribution_report $OUT gives the tables of attribution/EVALUATION.md; OPTIONS adds options
# (OPTIONS="--detection percentile --deletion 10 --randomization"). TEP manipulations: tep_manipulations.sbatch.

# SHAP needs the shap package, not in sip.sif: install it once next to the repository,
#   apptainer exec sip.sif pip install --target .pylibs --no-deps shap slicer
# (.pylibs is on PYTHONPATH below; without it the runs skip SHAP: config.json not_applicable)
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the folder sbatch was called from: the repository root
cd "$REPO"
OUT="${OUT:-outputs/attribution}"
MODELS="${MODELS:-models/swatchrono_*}"
METHODS="${METHODS:-MSE SM SG IG EG LEMNA SHAP SHATS CONDATTR FM STAGNN LOOKBACK LOOKBACK-ZR VALUE ZSCORE RANDOM}"
OPTIONS="${OPTIONS:-}"   # more options of main_attribution.py
SAMPLES="${SAMPLES:-150}"
DATASET="${DATASET:-SWAT-CLEAN}"
SERIES="${SERIES:-}"
DIRS=()
for D in $MODELS; do [[ -d "$D" ]] && DIRS+=("$D"); done
if [[ ${#DIRS[@]} -eq 0 ]]; then echo "ERROR: no model folder matches $MODELS"; exit 1; fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    if (( SLURM_ARRAY_TASK_ID >= ${#DIRS[@]} )); then
        echo "array task $SLURM_ARRAY_TASK_ID: only ${#DIRS[@]} model folders"; exit 0
    fi
    DIRS=("${DIRS[$SLURM_ARRAY_TASK_ID]}")
fi
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/git_commit.txt"
git diff > "$OUT/code_changes.patch"

for D in "${DIRS[@]}"; do
    NAME=$(basename "$D")
    if [[ -n "$SERIES" ]]; then
        DEST="$OUT/$NAME/${DATASET//:/_}/$(basename "$(dirname "$SERIES")")_$(basename "$SERIES" .npz)"
        EXTRA=(--series "$SERIES")
    else
        DEST="$OUT/$NAME/${DATASET//:/_}/clean"
        EXTRA=()
    fi
    mkdir -p "$DEST"
    /usr/bin/apptainer exec --nv \
        --bind "$REPO:$REPO" --pwd "$REPO" \
        --env "PYTHONPATH=$REPO:$REPO/.pylibs" \
        --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" \
        --env "TF_FORCE_GPU_ALLOW_GROWTH=true" \
        --env "PYTHONUNBUFFERED=1" \
        "$REPO/sip.sif" \
        python3 -u main_attribution.py --model-dir "$D" --dataset "$DATASET" --methods $METHODS \
            --samples "$SAMPLES" --out "$DEST" ${EXTRA[@]+"${EXTRA[@]}"} $OPTIONS \
        2>&1 | tee "$DEST/log.txt"
done
