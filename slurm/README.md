# Cluster scripts

Everything here is submitted **from the repository root** on the login node. The scripts
contain no user-specific path: a batch script uses the folder `sbatch` was called from
(`SLURM_SUBMIT_DIR`), a launcher the repository it is in; `REPO=<path>` overrides both.
The container image `sip.sif` is expected in the repository root. It is the image with
TensorFlow 2.12 (Python 3.10, CUDA 11.8) whose packages `requirements.txt` lists, pinned by
digest so that it cannot change under the experiments:

```sh
apptainer pull sip.sif docker://loriringhio97/tep_detectors@sha256:5bd511ccc54a82380d1fd208d0794863204bd36dbd20977496d356054073ce1e
```

Do not use `gionceschelli/diva_rl`: it is a PyTorch image without TensorFlow, and every
script here loads Keras models.

## Before the first job

Partition, time limit and QoS depend on the account. Check what yours may use
(`sinfo`, `sacctmgr show assoc user=$USER`) and adapt the `#SBATCH --partition` and
`#SBATCH --time` lines of the script (add `#SBATCH --qos=...` if needed), or pass them on
the command line, which takes precedence:

```sh
sbatch --partition=<p> --qos=<q> --time=08:00:00 --mail-user=<address> slurm/<script>.sbatch
```

Without `--mail-user`, Slurm sends the notifications to the submitting user.

## Scripts

| Script | What it does |
|---|---|
| `swat_chrono_seeds.sbatch` | trains the 18 reference detectors into `models/swatchrono_<arch>_s<seed>`: **this overwrites the tracked reference detectors** (`models/README.md`); to train new ones, change `RUN_NAME` in the script |
| `swat_model_search.sbatch` | hyperparameter search: one configuration of `model_search_grid.txt` per array element (`SEED=`, `GRID=`); table with `python3 -m tools.model_search_summary` |
| `retune_thresholds.sbatch` | re-chooses threshold and window of each detector; must reproduce the stored values |
| `per_attack_chrono.sbatch` | per-attack detection of the 18 detectors, no attacker |
| `bench.sbatch` | one task of a benchmark of `python3 -m icsdare bench CONFIG --tasks tasks.txt` per array task: `sbatch --array=0-$(($(wc -l < tasks.txt) - 1))%4 --export=ALL,TASKS=$PWD/tasks.txt slurm/bench.sbatch`; finished tasks (DONE) are skipped |
| `evaluate_detectors.sbatch` | IPAL-style evaluation (`evaluation/README.md`) of trained detectors, no attacker (`MODELS=`, `PARTS=`, `OUT=`) |
| `tep_manipulations.sbatch` | the TEP manipulations of Fung et al. against TEP detectors: IPAL metrics and attribution of each manipulation, spread over an array job (`sbatch --array=0-19 --export=ALL,MODELS="models/tep_*" slurm/tep_manipulations.sbatch`) |
| `attribution.sbatch` | attribution of the alarms to the manipulated features (`attribution/README.md`), one detector per array task: `sbatch --array=0-17 slurm/attribution.sbatch` (`MODELS=`, `DATASET=` (default SWAT-CLEAN), `METHODS=`, `SAMPLES=`, `SERIES=` for an attacked series, `OUT=`) |
| `swat_sweep.sbatch` | evasion sweep: 15 detectors x 6 budgets (array 0-89); `SWEEP_MODELS=lin` for the linear model |
| `final_round.sh` | launcher: retune, per-attack detection, CorrShift FEVA, linear model |
| `purification.sbatch` | generic worker: one line of a task file per array element |
| `purification_phase1.sh`, `_phase1b.sh`, `_phase2.sh`, `_phase2_margin.sh`, `_followup.sh`, `_phase3.sh` | launchers of the purification phases: `--plan` (write and count the tasks, queue nothing), no argument (queue), `--report` (tables and archive) |
| `archive/` | scripts of earlier attempts, kept as history; not maintained |

The purification launchers refuse to queue when tracked files have uncommitted changes
or `HEAD` is not `origin/main`: every result folder records the commit that produced it.
