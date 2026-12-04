#!/bin/bash
#SBATCH --job-name=tep_manip
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=24:00:00
#SBATCH --mail-type=FAIL
#SBATCH --output=slurm.tep_manip.%A_%a.out
#SBATCH --error=slurm.tep_manip.%A_%a.err

# The TEP manipulations of Fung et al. (data/TEP/README.md) against TEP detectors: for each
# manipulation in data/TEP/manipulations/, the IPAL metrics of the whole file
# (tools.evaluate_detectors --parts all) and the attribution of the alarms
# (main_attribution.py). Array task i takes the manipulations i, i+N, i+2N, ... (N = the
# array size), so --array=0-19 splits the 286 manipulations over 20 jobs.
#   sbatch --array=0-19 --export=ALL,MODELS="models/tep_*" slurm/tep_manipulations.sbatch
#   sbatch --array=0-9 --export=ALL,MODELS=models/tep_cnn_s7,METHODS="MSE SM IG" slurm/tep_manipulations.sbatch
# By default with Fung et al.'s protocol (attribution/EVALUATION.md): their detection rule, the early,
# best-guess, practical and practical+25 timings, the deletion check with the attack-free twin (and the
# cause/symptom metrics, on by default for TEP); OPTIONS replaces those options.
# Results: outputs/evaluation/TEP_<manipulation>/<model>/all.*, outputs/attribution/<model>/TEP_<manipulation>/clean/;
# afterwards: python3 -m tools.attribution_report outputs/attribution (Fung et al.'s tables and tests)

# SHAP needs the shap package, not in sip.sif: install it once next to the repository,
#   apptainer exec sip.sif pip install --target .pylibs --no-deps shap slicer
# (.pylibs is on PYTHONPATH below; without it the runs skip SHAP: config.json not_applicable)
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
MODELS="${MODELS:-models/tep_*}"
METHODS="${METHODS:-MSE SM SG IG EG LEMNA LEMNA-FUNG SHAP SHATS CONDATTR FM STAGNN LOOKBACK LOOKBACK-ZR VALUE ZSCORE RANDOM}"
SAMPLES="${SAMPLES:-150}"
OPTIONS="${OPTIONS:---detection percentile --timing early best-guess practical practical+25 --lemna-rows 3 --deletion 10 --deletion-reference twin}"
DIRS=()
for D in $MODELS; do [[ -d "$D" ]] && DIRS+=("$D"); done
if [[ ${#DIRS[@]} -eq 0 ]]; then echo "ERROR: no model folder matches $MODELS (train TEP detectors first: data/TEP/README.md)"; exit 1; fi
mapfile -t ALL < <(ls data/TEP/manipulations/TEP_test_*.csv 2>/dev/null | sed 's#.*/TEP_test_##; s#\.csv$##' | sort)
if [[ ${#ALL[@]} -eq 0 ]]; then echo "ERROR: no manipulation in data/TEP/manipulations (data/TEP/prepare_TEP.py extract)"; exit 1; fi
TASK="${SLURM_ARRAY_TASK_ID:-0}"; NTASKS="${SLURM_ARRAY_TASK_COUNT:-1}"
MINE=()
for ((k = TASK; k < ${#ALL[@]}; k += NTASKS)); do MINE+=("${ALL[$k]}"); done
echo "task $TASK of $NTASKS: ${#MINE[@]} of ${#ALL[@]} manipulations, models: ${DIRS[*]}"
mkdir -p outputs
git rev-parse HEAD > "outputs/tep_manipulations_commit.txt"

run() {
    /usr/bin/apptainer exec --nv --bind "$REPO:$REPO" --pwd "$REPO" \
        --env "PYTHONPATH=$REPO:$REPO/.pylibs" --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" \
        --env "TF_FORCE_GPU_ALLOW_GROWTH=true" --env "PYTHONUNBUFFERED=1" \
        "$REPO/sip.sif" python3 -u "$@"
}

for M in "${MINE[@]}"; do
    run -m tools.evaluate_detectors --dataset "TEP:$M" --parts all --out "outputs/evaluation/TEP_$M" "${DIRS[@]}"
    for D in "${DIRS[@]}"; do
        DEST="outputs/attribution/$(basename "$D")/TEP_$M/clean"
        mkdir -p "$DEST"
        run main_attribution.py --model-dir "$D" --dataset "TEP:$M" --methods $METHODS --samples "$SAMPLES" \
            $OPTIONS --out "$DEST" 2>&1 | tee "$DEST/log.txt"
    done
done
