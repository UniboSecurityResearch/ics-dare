#!/bin/bash
# Diffusion purification, PHASE 3: adversarial purification against the realistic
# concealment attacks of Erba et al. (November 2026).
#
# Question: an attacker disguises an ongoing attack as benign (Erba et al.: it rewrites,
# in real time, the current readings of the PLCs it controls; it cannot change readings
# already sent nor know future ones). If a purifier is put in front of the detector, is
# the attack recognised again?
#
#   bash slurm/purification_phase3.sh --plan     # writes and counts the tasks, queues nothing
#   bash slurm/purification_phase3.sh            # queues them (after any job already queued)
#   bash slurm/purification_phase3.sh --report   # any time: tables + archive $HOME/purification_phase3.tgz
#
# Three arrays, one after the other (afterany):
#  prep   train the MagNet reformer and the Defense-GAN generator (main_train_purifier.py);
#         black-box concealment of the 18 final-split attacks: replay and autoencoder,
#         controlled features stage-all and stage-sensors (main_purification.py conceal)
#  calib  every detector x purifier x variant: calibrate with level 0 (the stored detector,
#         checked) and the purifier's levels. Variants: plain; A = the prediction is
#         compared with the row as observed (--observed raw); B = the actuator channels are
#         not purified (--keep-actuators); AB = both
#  eval   every defense (detector x purifier x level x variant), and the undefended
#         detector: block rows flagged / attacks detected without attack, after the four
#         black-box concealments, and after the white-box attack of Erba & Tippenhauer
#         (DIMVA 2023) against the undefended detector (the attacker does not know the
#         purifier) and against the defended one (it does)
# Settings: SEED_DET=7 ARCHS="ae cnn dnn lstm gru lin" CONTROLLED=stage-all DRAWS=5 EOT=5
# WB_ITERS=50 BLOCK=64 CAL_DRAWS=0; purifiers and levels in PURIFIERS below.
set -euo pipefail
export LC_ALL=C
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # the repository this script is in
cd "$REPO"
P3=outputs/purification/phase3
DIFF=models/diffusion_swat_v1
MAGNET=models/purifier_magnet_swat_v1
DGAN=models/purifier_defensegan_swat_v1
LOOKAHEAD=outputs/purification/phase1_v2/denoiser_check/check.json
CONTEXT=128
STEPS=10
MODE="${1:-queue}"
# The evaluations were written to $P3/<run>/erba/ before `main_purification.py erba` became
# `evaluate`: stop rather than recompute them or count them twice in the report.
if compgen -G "$P3/*/erba" > /dev/null; then
    echo "ERROR: $P3 has old erba/ folders; rename each <run>/erba to <run>/eval (mv) and run again"; exit 1
fi

if [[ "$MODE" == "--report" ]]; then
    python3 -m tools.purification_report "$P3" | tee "$P3/report.txt"
    if [[ -f "$P3/jobs.txt" ]]; then
        IDS=$(awk '{print $2}' "$P3/jobs.txt" | paste -sd, -)
        sacct -j "$IDS" -P --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS > "$P3/sacct.txt" || true
        echo "== job states"; awk -F'|' 'NR>1 && $1 !~ /\./ {print $3}' "$P3/sacct.txt" | sort | uniq -c
        mkdir -p "$P3/failed_logs"
        for j in $(awk -F'|' 'NR>1 && $1 ~ /_[0-9]+$/ && $3 != "COMPLETED" && $3 != "RUNNING" && $3 != "PENDING" {print $1}' "$P3/sacct.txt"); do
            cp "slurm.purif.$j.out" "slurm.purif.$j.err" "$P3/failed_logs/" 2>/dev/null || true
        done
        cat "$P3/jobs.txt"
    fi
    tar czf "$HOME/purification_phase3.tgz" --exclude='*.npz' -C outputs/purification phase3
    echo "== archive: $HOME/purification_phase3.tgz ($(du -h "$HOME/purification_phase3.tgz" | cut -f1))"
    exit 0
fi
if [[ "$MODE" != "queue" && "$MODE" != "--plan" ]]; then echo "usage: see the header"; exit 1; fi

SEED_DET="${SEED_DET:-7}"
ARCHS="${ARCHS:-ae cnn dnn lstm gru lin}"
CONTROLLED="${CONTROLLED:-stage-all}"
DRAWS="${DRAWS:-5}"
EOT="${EOT:-5}"
WB_ITERS="${WB_ITERS:-50}"
BLOCK="${BLOCK:-64}"
CAL_DRAWS="${CAL_DRAWS:-0}"
VARIANTS="plain A B AB"
# kind|levels|options (purification/purifiers.py; level 0 is always added)
PURIFIERS="diffpure|50 100|
smooth|5|
quantize|0.05|
score|50|n_langevin=10 step_ratio=0.1
bounded|0.05|t_density=10 n_iter=10
magnet|1|
defensegan|1|restarts=4 iters=50 lr=0.05
stageimpute|1000|steps=20 resample=2"
# stageimpute (every stage regenerated from the others) is defined only with the raw
# observation: variants A and AB (calibrate refuses the others)
valid() { [[ "$1" != stageimpute || "$2" == A || "$2" == AB ]]; }
RUNS=(); for M in $ARCHS; do RUNS+=("swatchrono_${M}_s${SEED_DET}"); done
CONCEALS=(); for A in replay autoencoder; do for C in stage-all stage-sensors; do CONCEALS+=("${A}_${C}"); done; done

kof() { if (( $1 == 0 )); then echo 0; elif (( $1 < STEPS )); then echo "$1"; else echo "$STEPS"; fi; }
suffix() { case "$1" in plain) echo "";; A) echo "_rawobs";; B) echo "_keepact";; AB) echo "_keepact_rawobs";; esac; }
flags() { case "$1" in plain) echo "";; A) echo "--observed raw";; B) echo "--keep-actuators";; AB) echo "--keep-actuators --observed raw";; esac; }
# tag <kind> <level> <variant>: the names written by main_purification.calibration_tag
tag() {
    if [[ "$1" == diffpure ]]; then printf "tstar%04d_k%03d_ddpm%s" "$2" "$(kof "$2")" "$(suffix "$3")"
    else printf "%s_l%g%s" "$1" "$2" "$(suffix "$3")"; fi
}

if [[ "$MODE" == "queue" ]]; then
    git fetch -q origin
    if [[ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]]; then
        echo "ERROR: HEAD is not origin/main. Pull (or push) first."; exit 1
    fi
    if ! git diff --quiet || ! git diff --cached --quiet; then
        echo "ERROR: tracked files have uncommitted changes"; git status --short | grep -v '^??'; exit 1
    fi
    if [[ -f "$P3/jobs.txt" ]]; then echo "ERROR: $P3/jobs.txt exists: phase 3 was already queued"; exit 1; fi
    if [[ ! -f "$DIFF/weights.npz" ]]; then echo "ERROR: $DIFF not trained (phase 1)"; exit 1; fi
    if [[ ! -f "$LOOKAHEAD" ]]; then echo "ERROR: missing $LOOKAHEAD"; exit 1; fi
    for RUN in "${RUNS[@]}"; do
        if [[ ! -d "models/$RUN" ]]; then echo "ERROR: missing models/$RUN"; exit 1; fi
    done
    TD=$P3/tasks
else
    TD=$P3/plan
    rm -rf "$TD"
fi
mkdir -p "$TD"
PT=$TD/prep.txt; CT=$TD/calib.txt; ET=$TD/eval.txt
: > "$PT"; : > "$CT"; : > "$ET"
SKIPPED=0
done_already() { [[ -e "$1/DONE" ]]; }
add() {  # add <task file> <output folder> <script and arguments...>
    local F=$1 O=$2; shift 2
    if done_already "$O"; then SKIPPED=$((SKIPPED + 1)); return; fi
    echo "$O $* --out $O" >> "$F"
}

# ---- prep ---------------------------------------------------------------------------
[[ -f "$MAGNET/config.json" ]] || add "$PT" "$MAGNET" main_train_purifier.py SWAT-CLEAN --kind magnet
[[ -f "$DGAN/config.json" ]] || add "$PT" "$DGAN" main_train_purifier.py SWAT-CLEAN --kind defensegan
for C in "${CONCEALS[@]}"; do
    add "$PT" "$P3/conceal/$C" main_purification.py conceal --dataset SWAT-CLEAN --attack "${C%%_*}" --controlled "${C#*_}"
done

# ---- calibrations ----------------------------------------------------------------------
while IFS='|' read -r KIND LEVELS OPTS; do
    case "$KIND" in
        diffpure) SPEC="--purifier diffpure --diffusion $DIFF --steps $STEPS --sampler ddpm --t-star 0 $LEVELS";;
        score|bounded|stageimpute) SPEC="--purifier $KIND --diffusion $DIFF --levels 0 $LEVELS";;
        magnet) SPEC="--purifier magnet --purifier-model $MAGNET --levels 0 $LEVELS";;
        defensegan) SPEC="--purifier defensegan --purifier-model $DGAN --levels 0 $LEVELS";;
        *) SPEC="--purifier $KIND --levels 0 $LEVELS";;
    esac
    [[ -n "$OPTS" ]] && SPEC="$SPEC --purifier-opt $OPTS"
    for V in $VARIANTS; do valid "$KIND" "$V" || continue; for RUN in "${RUNS[@]}"; do
        add "$CT" "$P3/$RUN/calib/${KIND}_$V" main_purification.py calibrate --dataset SWAT-CLEAN --model-dir "models/$RUN" \
            --context $CONTEXT --lookahead $LOOKAHEAD --draws "$CAL_DRAWS" $SPEC $(flags "$V")
    done; done
done <<< "$PURIFIERS"

# ---- evaluations ------------------------------------------------------------------------
NPZ=""; for C in "${CONCEALS[@]}"; do NPZ="$NPZ $P3/conceal/$C/concealed.npz"; done
ev() {  # ev <run> <calib folder> <defense tag> <level-0 tag> <output folder> <white-box targets...>
    local RUN=$1 C=$2 T=$3 T0=$4 O=$5; shift 5
    add "$ET" "$O" main_purification.py evaluate --dataset SWAT-CLEAN --model-dir "models/$RUN" \
        --defense "$C/defense_$T.json" --require-reproduction "$C/$T0.json" --concealed$NPZ --whitebox "$@" \
        --controlled "$CONTROLLED" --wb-iters "$WB_ITERS" --eot "$EOT" --eval-draws "$DRAWS" --block-length "$BLOCK"
}
for RUN in "${RUNS[@]}"; do   # the undefended detector (level 0 of the plain DiffPure calibration)
    C=$P3/$RUN/calib/diffpure_plain
    ev "$RUN" "$C" "$(tag diffpure 0 plain)" "$(tag diffpure 0 plain)" "$P3/$RUN/eval/none" undefended
done
while IFS='|' read -r KIND LEVELS OPTS; do
    for L in $LEVELS; do for V in $VARIANTS; do valid "$KIND" "$V" || continue; for RUN in "${RUNS[@]}"; do
        C=$P3/$RUN/calib/${KIND}_$V
        ev "$RUN" "$C" "$(tag "$KIND" "$L" "$V")" "$(tag "$KIND" 0 "$V")" "$P3/$RUN/eval/${KIND}_l${L}_$V" undefended defended
    done; done; done
done <<< "$PURIFIERS"

# ---- checks ----------------------------------------------------------------------------
NP=$(wc -l < "$PT"); NC=$(wc -l < "$CT"); NE=$(wc -l < "$ET")
for F in "$PT" "$CT" "$ET"; do
    BAD=$(awk '{ ok = 0; for (i = 2; i < NF; i++) if ($i == "--out" && $(i + 1) == $1) ok = 1; if (!ok) print NR }' "$F" | head -3)
    if [[ -n "$BAD" ]]; then echo "ERROR: $F lines $BAD lack --out <their folder>"; exit 1; fi
done
if [[ $(cat "$PT" "$CT" "$ET" | awk '{print $1}' | sort | uniq -d | wc -l) -ne 0 ]]; then
    echo "ERROR: duplicate output folders"; cat "$PT" "$CT" "$ET" | awk '{print $1}' | sort | uniq -d | head; exit 1
fi
# every defense an evaluation reads is written by a calibration task (or exists)
MISSING=$(grep -o -- '--defense [^ ]*' "$ET" | awk '{print $2}' | sort -u | while read -r DEF; do
    # awk reads the whole file: with "awk | grep -q" under pipefail, grep leaving at the first
    # match can kill awk (SIGPIPE) and turn a match into a failure, now and then
    if [[ ! -f "$DEF" ]] && ! awk -v d="$(dirname "$DEF")" '$1 == d {f = 1} END {exit !f}' "$CT"; then echo "$DEF"; fi
done)
if [[ -n "$MISSING" ]]; then echo "ERROR: no calibration writes:"; echo "$MISSING" | head; exit 1; fi
if command -v python3 > /dev/null && python3 -c "import tensorflow" 2> /dev/null; then
    python3 -m purification.check_tasks "$PT" "$CT" "$ET" || exit 1
else
    echo "note: no TensorFlow here, task arguments not parsed (the --out check passed)"
fi
CFG="SEED_DET=$SEED_DET ARCHS=$ARCHS CONTROLLED=$CONTROLLED DRAWS=$DRAWS EOT=$EOT WB_ITERS=$WB_ITERS BLOCK=$BLOCK CAL_DRAWS=$CAL_DRAWS"
echo "$CFG"
echo "purifiers:"; echo "$PURIFIERS" | sed 's/^/  /'
echo "prep: $NP tasks; calibrations: $NC; evaluations: $NE; $SKIPPED tasks already done (not queued)"
if [[ "$MODE" == "--plan" ]]; then echo "plan only, nothing queued; task files in $TD"; exit 0; fi

mkdir -p "$P3"
echo "phase 3, commit $(git rev-parse --short HEAD), $(date -Is); $CFG" >> "$P3/commit.txt"
sub() { local id; id=$(sbatch --parsable "$@"); echo "${id%%;*}"; }
DEP=()
QUEUED=$(squeue -u "$USER" -h -o "%F" | sort -u | paste -sd: -)
if [[ -n "$QUEUED" ]]; then DEP=(--dependency=afterany:"$QUEUED"); echo "phase 3 starts after the jobs already queued ($QUEUED)"; fi
: > "$P3/jobs.txt"
if (( NP > 0 )); then
    J=$(sub --array=0-$((NP - 1))%3 --time=08:00:00 --mail-type=FAIL "${DEP[@]}" --export=ALL,TASKS="$REPO/$PT" slurm/purification.sbatch)
    echo "phase3_prep $J" >> "$P3/jobs.txt"; DEP=(--dependency=afterany:"$J")
fi
if (( NC > 0 )); then
    J=$(sub --array=0-$((NC - 1))%3 --time=08:00:00 --mail-type=FAIL "${DEP[@]}" --export=ALL,TASKS="$REPO/$CT" slurm/purification.sbatch)
    echo "phase3_calib $J" >> "$P3/jobs.txt"; DEP=(--dependency=afterany:"$J")
fi
if (( NE > 0 )); then
    J=$(sub --array=0-$((NE - 1))%3 --time=12:00:00 --mail-type=END,FAIL "${DEP[@]}" --export=ALL,TASKS="$REPO/$ET" slurm/purification.sbatch)
    echo "phase3_eval $J" >> "$P3/jobs.txt"
fi
cat "$P3/jobs.txt"
echo "Report, also while running: bash slurm/purification_phase3.sh --report"
