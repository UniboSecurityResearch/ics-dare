#!/bin/bash
#SBATCH --job-name=bench
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=12:00:00
#SBATCH --mail-type=FAIL
#SBATCH --output=slurm.bench.%A_%a.out
#SBATCH --error=slurm.bench.%A_%a.err

# One task of a benchmark (icsdare/bench.py) per array task:
#   python3 -m icsdare bench CONFIG --tasks tasks.txt
#   sbatch --array=0-$(($(wc -l < tasks.txt) - 1))%4 --export=ALL,TASKS=$PWD/tasks.txt slurm/bench.sbatch
#   python3 -m icsdare results OUT          # when all are done
# Line SLURM_ARRAY_TASK_ID (0-based) of TASKS is "<output folder> <python arguments...>",
# shell-quoted. A task whose folder has DONE is skipped, so a failed array can be
# resubmitted as it is; the folder gets the git commit, the uncommitted diff and the log.

set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the folder sbatch was called from: the repository root
IMAGE="$REPO/sip.sif"
: "${TASKS:?TASKS=<task file> is required}"
cd "$REPO"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
if [[ -z "$LINE" ]]; then echo "ERROR: no line $SLURM_ARRAY_TASK_ID in $TASKS"; exit 1; fi
eval "set -- $LINE"
OUTDIR="$1"; shift
if [[ -e "$OUTDIR/DONE" ]]; then echo "SKIP: $OUTDIR already done"; exit 0; fi
mkdir -p "$OUTDIR"
git -C "$REPO" rev-parse HEAD > "$OUTDIR/git_commit.txt"
git -C "$REPO" diff > "$OUTDIR/code_changes.patch"
echo "TASK $SLURM_ARRAY_TASK_ID: python3 $*"
echo "HOST=$(hostname) GPU=${CUDA_VISIBLE_DEVICES:-} START=$(date -Is)"

set +e
/usr/bin/apptainer exec --nv \
    --bind "$REPO:$REPO" --pwd "$REPO" \
    --env "PYTHONPATH=$REPO" \
    --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" \
    --env "TF_FORCE_GPU_ALLOW_GROWTH=true" \
    --env "PYTHONUNBUFFERED=1" \
    "$IMAGE" \
    python3 -u "$@" 2>&1 | tee "$OUTDIR/log.txt"
STATUS=${PIPESTATUS[0]}
set -e
echo "EXIT $STATUS $(date -Is)"
if [[ $STATUS -eq 0 ]]; then touch "$OUTDIR/DONE"; fi
exit $STATUS
