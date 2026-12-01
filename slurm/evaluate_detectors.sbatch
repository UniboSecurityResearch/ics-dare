#!/bin/bash
#SBATCH --job-name=evaluate
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=04:00:00
#SBATCH --mail-type=FAIL
#SBATCH --output=slurm.evaluate.%j.out
#SBATCH --error=slurm.evaluate.%j.err

# IPAL-style evaluation (evaluation/README.md) of trained detectors on clean data: point,
# scenario and time-aware metrics on the tuning and final parts of the test file.
#   sbatch slurm/evaluate_detectors.sbatch                       # the 18 swatchrono_* detectors
#   sbatch --export=ALL,MODELS="models/search_*_s7" slurm/evaluate_detectors.sbatch
#   sbatch --export=ALL,OUT=outputs/evaluation_v2,PARTS=final slurm/evaluate_detectors.sbatch
# Results: $OUT/<model>/{tune,final}.{ipal.gz,attacks.json,metrics.json},
# $OUT/summary_{tune,final}.csv, $OUT/log.txt.

set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the folder sbatch was called from: the repository root
cd "$REPO"
OUT="${OUT:-outputs/evaluation}"
PARTS="${PARTS:-tune final}"
MODELS="${MODELS:-models/swatchrono_*}"
DIRS=()
for D in $MODELS; do [[ -d "$D" ]] && DIRS+=("$D"); done
if [[ ${#DIRS[@]} -eq 0 ]]; then echo "ERROR: no model folder matches $MODELS"; exit 1; fi
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/git_commit.txt"
git diff > "$OUT/code_changes.patch"

/usr/bin/apptainer exec --nv \
    --bind "$REPO:$REPO" --pwd "$REPO" \
    --env "PYTHONPATH=$REPO" \
    --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" \
    --env "TF_FORCE_GPU_ALLOW_GROWTH=true" \
    --env "PYTHONUNBUFFERED=1" \
    "$REPO/sip.sif" \
    python3 -u -m tools.evaluate_detectors --out "$OUT" --parts $PARTS "${DIRS[@]}" \
    2>&1 | tee "$OUT/log.txt"
